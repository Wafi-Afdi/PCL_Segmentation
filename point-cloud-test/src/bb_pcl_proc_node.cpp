#include <mutex>
#include <vector>
#include <memory>
#include <algorithm>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>

#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/console/print.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/random_sample.h>
#include <pcl/filters/crop_box.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "pcl_cstm_msg/msg/point_cloud_array.hpp"
#include "pcl_cstm_msg/msg/v_cylinders_fit.hpp"
#include "pcl_cstm_msg/msg/tracked_cylinder_array.hpp"
#include "point-cloud-test/pcl_processor.h"
#include "point-cloud-test/pcl_filter.h"
#include "point-cloud-test/perception_tf.hpp"
#include "point-cloud-test/global_cylinder_manager.hpp"
#include "point-cloud-test/custom_types.h"

#include "zed_msgs/msg/objects_stamped.hpp"

namespace point_cloud_test
{


  class BB_PCL_Proc_Node : public rclcpp::Node
  {
  public:
    BB_PCL_Proc_Node()
        : Node("bb_pcl_proc_node")
    {
      int clustering_method_params = 1;
      int ground_removal_method_params = 1;

      this->declare_parameter<bool>("use_odom_pcl_pair", true);
      this->declare_parameter<float>("voxel_size", 0.3);
      this->declare_parameter<int>("max_pcl_points", 450000);
      this->declare_parameter<int>("callback_time", 500);
      this->declare_parameter<std::vector<std::string>>(
        "object_label_target", 
        {"pohon", "bunga"}
      );
      this->declare_parameter<std::string>("map_frame", "map");

      // ground removal
      this->declare_parameter<int>("ground_removal.method", 1);
      
      this->get_parameter("ground_removal.method", ground_removal_method_params);
      this->ground_removal_method = castGroundRemovalMethod(ground_removal_method_params);

      // clustering params
      this->declare_parameter<int>("clustering_params.method", 0);
      this->declare_parameter<float>("clustering_params.euclidean_clustering.max_z_mean", 0.4);
      this->declare_parameter<float>("clustering_params.euclidean_clustering.max_z_variance", 0.1);
      this->declare_parameter<float>("clustering_params.euclidean_clustering.distance_tolerance", 0.5);
      this->declare_parameter<float>("clustering_params.region_growing.max_degrees", 3.0);
      this->declare_parameter<float>("clustering_params.region_growing.curvature_threshold", 1.0);
      

      this->get_parameter("clustering_params.method", clustering_method_params);
      this->get_parameter("clustering_params.euclidean_clustering.max_z_mean", euclidean_max_z_mean);
      this->get_parameter("clustering_params.euclidean_clustering.max_z_variance", euclidean_max_z_variance);
      this->get_parameter("clustering_params.euclidean_clustering.distance_tolerance", euclidean_max_distance);
      this->get_parameter("clustering_params.region_growing.max_degrees", regionGrowing_max_degrees);
      this->get_parameter("clustering_params.region_growing.curvature_threshold", regionGrowing_curvature_threshold);
      this->clustering_method = castClusteringMethod(clustering_method_params);

      bool is_use_odom_pcl_pair = false;
      int callback_time = 500;

      this->get_parameter("use_odom_pcl_pair", is_use_odom_pcl_pair);
      this->get_parameter("voxel_size", voxel_size);
      this->get_parameter("max_pcl_points", max_pcl_points);
      this->get_parameter("callback_time", callback_time);
      this->get_parameter("map_frame", map_frame_);

      object_label_target = this->get_parameter("object_label_target").as_string_array();

      const bool use_perception_tf = this->declare_parameter<bool>("use_perception_tf", true);
      detection_sensor_frame_ = this->declare_parameter<std::string>("detection_sensor_frame", "");

      sub_object_det_ = this->create_subscription<zed_msgs::msg::ObjectsStamped>(
          "/zed/zed_node/obj_det/objects", 10,
          std::bind(&BB_PCL_Proc_Node::callback_obj_det, this, std::placeholders::_1));

      if (use_perception_tf)
      {
        if (map_frame_.empty())
        {
          throw std::invalid_argument("map_frame must be set in perception TF mode");
        }
        perception_tf_ = std::make_unique<PerceptionTf>(*this);
      }
      else
      {
        rclcpp::SubscriptionOptions sub_opts;
        sync_cb_group_ = create_callback_group(
            rclcpp::CallbackGroupType::Reentrant);
        sub_opts.callback_group = sync_cb_group_;

        cloud_sub_.subscribe(this, "/input_cloud",
                              rclcpp::QoS(10).reliable().get_rmw_qos_profile(), sub_opts);

        if (is_use_odom_pcl_pair) {
          odom_sub_.subscribe(this, "/odom", rclcpp::QoS(10).reliable().get_rmw_qos_profile(), sub_opts);
          sync_PCL_Odometry_ = std::make_shared<SynchronizerPCLAndOdometry>(
              SyncPolicyPCLAndOdometry(10), cloud_sub_, odom_sub_);
          sync_PCL_Odometry_->registerCallback(&BB_PCL_Proc_Node::sync_callback_odom_pcl, this);
        } else {
          pose_sub_.subscribe(this, "/pose", rclcpp::QoS(10).reliable().get_rmw_qos_profile(), sub_opts);
          sync_PCL_PoseStamped_ = std::make_shared<SynchronizerPCLAndPoseStamped>(
              SyncPolicyPCLAndPoseStamped(10), cloud_sub_, pose_sub_);
          sync_PCL_PoseStamped_->registerCallback(&BB_PCL_Proc_Node::sync_callback_pose_pcl, this);
        }
      }

      cylinder_pub_ = create_publisher<pcl_cstm_msg::msg::VCylindersFit>(
          "/cylinders", rclcpp::SensorDataQoS());

      global_cylinder_pub_ = create_publisher<pcl_cstm_msg::msg::TrackedCylinderArray>(
          "/global/cylinders", rclcpp::SensorDataQoS());

      cylinder_markers_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>(
          "/cylinder_markers", rclcpp::QoS(10));

      timer_ = create_wall_timer(
          std::chrono::milliseconds(callback_time),
          [this]()
          { timer_callback(); });

      RCLCPP_INFO(get_logger(), "BB_PCL_PROC_NODE: Initialized");
    }

  private:
    /* Palet warna untuk visualisasi di RVIZ melalui Visualization Markers*/
    std::array<float, 4> marker_color_for_label(const std::string &label) const
    {
      static constexpr std::array<std::array<float, 3>, 8> palette{{
          {{0.90f, 0.15f, 0.15f}},
          {{0.15f, 0.75f, 0.20f}},
          {{0.15f, 0.35f, 0.95f}},
          {{0.95f, 0.70f, 0.10f}},
          {{0.70f, 0.20f, 0.90f}},
          {{0.10f, 0.80f, 0.80f}},
          {{0.95f, 0.40f, 0.70f}},
          {{0.55f, 0.35f, 0.15f}},
      }};

      const auto iterator = std::find(
          object_label_target.begin(),
          object_label_target.end(),
          label);

      const std::size_t label_index = iterator == object_label_target.end()
          ? 0U
          : static_cast<std::size_t>(
                std::distance(object_label_target.begin(), iterator));

      const auto &rgb = palette[label_index % palette.size()];
      return {rgb[0], rgb[1], rgb[2], 0.80f};
    }

    void publish_cylinder_markers(
      const std::vector<TrackedCylinder> &tracked,
      const rclcpp::Time &stamp
    )
    {
      visualization_msgs::msg::MarkerArray marker_array_msg;

      visualization_msgs::msg::Marker clear_marker;
      clear_marker.header.stamp = stamp;
      clear_marker.header.frame_id = map_frame_;
      clear_marker.action = visualization_msgs::msg::Marker::DELETEALL;
      marker_array_msg.markers.push_back(clear_marker);

      for (const auto &cylinder : tracked)
      {
        visualization_msgs::msg::Marker marker;
        marker.header.stamp = stamp;
        marker.header.frame_id = map_frame_;
        marker.ns = "bb_cylinders_" + cylinder.type;
        marker.id = static_cast<int>(cylinder.id);
        marker.type = visualization_msgs::msg::Marker::CYLINDER;
        marker.action = visualization_msgs::msg::Marker::ADD;

        marker.pose.position.x = cylinder.center_x;
        marker.pose.position.y = cylinder.center_y;
        marker.pose.position.z = cylinder.center_z;

        Eigen::Vector3f z_axis(0.0f, 0.0f, 1.0f);
        Eigen::Vector3f cylinder_axis(
            cylinder.dir_x,
            cylinder.dir_y,
            cylinder.dir_z);
        if (cylinder_axis.z() < 0.0f)
        {
          cylinder_axis = -cylinder_axis;
        }

        Eigen::Quaternionf orientation;
        orientation.setFromTwoVectors(z_axis, cylinder_axis);
        marker.pose.orientation.x = orientation.x();
        marker.pose.orientation.y = orientation.y();
        marker.pose.orientation.z = orientation.z();
        marker.pose.orientation.w = orientation.w();

        marker.scale.x = 2.0 * cylinder.radius;
        marker.scale.y = 2.0 * cylinder.radius;
        marker.scale.z = cylinder.height;

        const auto color = marker_color_for_label(cylinder.type);
        marker.color.r = color[0];
        marker.color.g = color[1];
        marker.color.b = color[2];
        marker.color.a = color[3];

        marker_array_msg.markers.push_back(std::move(marker));
      }

      // The DELETEALL marker clears cylinders that disappeared this cycle.
      cylinder_markers_pub_->publish(marker_array_msg);
    }


    void callback_obj_det(const zed_msgs::msg::ObjectsStamped::ConstSharedPtr &obj_det_msg) {
      std::lock_guard<std::mutex> lock(obj_det_mutex_);
      latest_object_det_ = obj_det_msg;
    }

    void sync_callback_pose_pcl(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_msg,
        const geometry_msgs::msg::PoseStamped::ConstSharedPtr &pose_msg)
    {
      std::lock_guard<std::mutex> lock(swap_mutex_);
      write_buffer_->emplace_back(CloudPosePair{cloud_msg, pose_msg});
    }

    void sync_callback_odom_pcl(
        const sensor_msgs::msg::PointCloud2::ConstSharedPtr &cloud_msg,
        const nav_msgs::msg::Odometry::ConstSharedPtr &odom_msg)
    {
      auto pose_ptr = std::make_shared<geometry_msgs::msg::PoseStamped>();
      pose_ptr->pose = odom_msg->pose.pose;
      pose_ptr->header = odom_msg->header;
      std::lock_guard<std::mutex> lock(swap_mutex_);
      write_buffer_->emplace_back(CloudPosePair{cloud_msg, pose_ptr});
    }

    void timer_callback()
    {
      geometry_msgs::msg::PoseStamped sensor_pose;
      if (!perception_tf_)
      {
        std::lock_guard<std::mutex> lock(swap_mutex_);
        std::swap(write_buffer_, process_buffer_);
        if (process_buffer_->empty())
        {
          return;
        }
        sensor_pose = *process_buffer_->back().pose;
        process_buffer_->clear();
      }

      zed_msgs::msg::ObjectsStamped::ConstSharedPtr detections;
      {
        std::lock_guard<std::mutex> lock(obj_det_mutex_);
        detections = latest_object_det_;
      }
      if (!detections)
      {
        return;
      }

      rclcpp::Time result_stamp = now();
      if (perception_tf_)
      {
        if (detections == last_processed_detection_ || detections->objects.empty())
        {
          return;
        }

        // Look up the pose for the detection itself. A newer cloud may have
        // been captured after the vehicle has already moved or turned.
        const auto world_from_sensor = perception_tf_->lookup_sensor_pose(
            map_frame_, detections->header, detection_sensor_frame_);
        if (!world_from_sensor)
        {
          // Leave this detection pending while TF catches up.
          return;
        }

        result_stamp = rclcpp::Time(detections->header.stamp, get_clock()->get_clock_type());
        sensor_pose.header.stamp = result_stamp;
        sensor_pose.header.frame_id = map_frame_;
        const auto &position = world_from_sensor->translation();
        const Eigen::Quaterniond orientation(world_from_sensor->linear());
        sensor_pose.pose.position.x = position.x();
        sensor_pose.pose.position.y = position.y();
        sensor_pose.pose.position.z = position.z();
        sensor_pose.pose.orientation.x = orientation.x();
        sensor_pose.pose.orientation.y = orientation.y();
        sensor_pose.pose.orientation.z = orientation.z();
        sensor_pose.pose.orientation.w = orientation.w();
        last_processed_detection_ = detections;
      }

      if (!detections->objects.empty())
      {

        std::vector<CylinderParams> params_vec;
        params_vec.reserve(detections->objects.size());

        int is_valid = 0;
        int is_point = 0;
        auto time_fit_start = std::chrono::high_resolution_clock::now();
        for (const auto &obj : detections->objects)
        {
          if (std::find(object_label_target.begin(), object_label_target.end(), obj.label) == object_label_target.end()) {
            continue;
          }
          auto params = fitCylinderZAxis(obj, sensor_pose);
          params.type = obj.label;
          params_vec.push_back(params);

          pcl_cstm_msg::msg::CylinderFit cyl_msg;
          cyl_msg.header.stamp = result_stamp;
          cyl_msg.header.frame_id = map_frame_;
          cyl_msg.radius = params.radius;
          cyl_msg.height = params.height;
          cyl_msg.confidence = params.confidence;

          cyl_msg.pose.position.x = params.center_x;
          cyl_msg.pose.position.y = params.center_y;
          cyl_msg.pose.position.z = params.center_z;

          Eigen::Vector3f z_axis(0.0f, 0.0f, 1.0f);
          Eigen::Vector3f cylinder_axis(params.dir_x, params.dir_y, params.dir_z);
          if (cylinder_axis.z() < 0)
          {
            cylinder_axis = -cylinder_axis;
          }

          Eigen::Quaternionf q;
          q.setFromTwoVectors(z_axis, cylinder_axis);

          cyl_msg.pose.orientation.x = q.x();
          cyl_msg.pose.orientation.y = q.y();
          cyl_msg.pose.orientation.z = q.z();
          cyl_msg.pose.orientation.w = q.w();

          cyl_msg.is_valid = params.isValid;

          if (params.isValid)
          {
            is_valid++;
            RCLCPP_INFO(get_logger(), "Cylinder Tracked: height %lf radius %lf, valid: %d", cyl_msg.height, cyl_msg.radius, is_valid);
          }
        }
        auto time_fit_end = std::chrono::high_resolution_clock::now();

        double time_fit_ms =
            std::chrono::duration_cast<std::chrono::microseconds>(time_fit_end - time_fit_start)
                .count() /
            1000.0;
        RCLCPP_INFO(get_logger(), "Total Fit: %lf ms, valid: %d", time_fit_ms, is_valid);

        std::vector<TrackedCylinder> tracked;

        auto time_manager_start = std::chrono::high_resolution_clock::now();
        global_manager_.process(params_vec, tracked);
        auto time_manager_end = std::chrono::high_resolution_clock::now();

        double time_manager_ms =
            std::chrono::duration_cast<std::chrono::microseconds>(time_manager_end - time_manager_start)
                .count() /
            1000.0;
        RCLCPP_INFO(get_logger(), "Total Manager: %lf ms", time_manager_ms);

        pcl_cstm_msg::msg::TrackedCylinderArray tracked_msg;
        tracked_msg.header.stamp = result_stamp;
        tracked_msg.header.frame_id = map_frame_;

        for (const auto &t : tracked)
        {
          pcl_cstm_msg::msg::TrackedCylinder tc_msg;
          tc_msg.id = t.id;
          tc_msg.seen_count = t.seen_count;
          tc_msg.missed_count = t.missed_count;
          tc_msg.cylinder.header.stamp = result_stamp;
          tc_msg.cylinder.header.frame_id = map_frame_;
          tc_msg.cylinder.radius = t.radius;
          tc_msg.cylinder.height = t.height;
          tc_msg.cylinder.confidence = t.confidence;
          tc_msg.cylinder.pose.position.x = t.center_x;
          tc_msg.cylinder.pose.position.y = t.center_y;
          tc_msg.cylinder.pose.position.z = t.center_z;
          tc_msg.type = t.type;

          Eigen::Vector3f z_axis(0.0f, 0.0f, 1.0f);
          Eigen::Vector3f cylinder_axis(t.dir_x, t.dir_y, t.dir_z);
          if (cylinder_axis.z() < 0)
          {
            cylinder_axis = -cylinder_axis;
          }

          Eigen::Quaternionf q;
          q.setFromTwoVectors(z_axis, cylinder_axis);

          tc_msg.cylinder.pose.orientation.x = q.x();
          tc_msg.cylinder.pose.orientation.y = q.y();
          tc_msg.cylinder.pose.orientation.z = q.z();
          tc_msg.cylinder.pose.orientation.w = q.w();

          tc_msg.cylinder.is_valid = true;
          tracked_msg.cylinders.push_back(std::move(tc_msg));
        }

        global_cylinder_pub_->publish(tracked_msg);
          
        publish_cylinder_markers(tracked, result_stamp);
      }

    }

    std::unique_ptr<PerceptionTf> perception_tf_;
    std::string detection_sensor_frame_;
    rclcpp::CallbackGroup::SharedPtr sync_cb_group_;

    message_filters::Subscriber<sensor_msgs::msg::PointCloud2> cloud_sub_;
    message_filters::Subscriber<geometry_msgs::msg::PoseStamped> pose_sub_;
    message_filters::Subscriber<nav_msgs::msg::Odometry> odom_sub_;

    using SyncPolicyPCLAndOdometry = message_filters::sync_policies::ApproximateTime<
        sensor_msgs::msg::PointCloud2, nav_msgs::msg::Odometry>;
    using SyncPolicyPCLAndPoseStamped = message_filters::sync_policies::ApproximateTime<
        sensor_msgs::msg::PointCloud2, geometry_msgs::msg::PoseStamped>;

    using SynchronizerPCLAndPoseStamped = message_filters::Synchronizer<SyncPolicyPCLAndPoseStamped>;
    std::shared_ptr<SynchronizerPCLAndPoseStamped> sync_PCL_PoseStamped_;

    using SynchronizerPCLAndOdometry = message_filters::Synchronizer<SyncPolicyPCLAndOdometry>;
    std::shared_ptr<SynchronizerPCLAndOdometry> sync_PCL_Odometry_;

    rclcpp::Publisher<pcl_cstm_msg::msg::VCylindersFit>::SharedPtr cylinder_pub_;
    rclcpp::Publisher<pcl_cstm_msg::msg::TrackedCylinderArray>::SharedPtr global_cylinder_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr cylinder_markers_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    std::mutex obj_det_mutex_;
    rclcpp::Subscription<zed_msgs::msg::ObjectsStamped>::SharedPtr sub_object_det_;
    zed_msgs::msg::ObjectsStamped::ConstSharedPtr latest_object_det_;
    // Only the timer accesses this pointer. Process each detection at most once.
    zed_msgs::msg::ObjectsStamped::ConstSharedPtr last_processed_detection_;

    std::shared_ptr<std::vector<CloudPosePair>> write_buffer_{
        std::make_shared<std::vector<CloudPosePair>>()};
    std::shared_ptr<std::vector<CloudPosePair>> process_buffer_{
        std::make_shared<std::vector<CloudPosePair>>()};
    std::mutex swap_mutex_;

    GlobalCylinderManager global_manager_{2.0f};

    float voxel_size = 0.3f;
    int max_pcl_points = 450000;

    GroundRemovalMethod ground_removal_method = RANSAC;

    ClusteringMethod clustering_method = EuclideanClustering;
    float euclidean_max_z_mean = 0.4;
    float euclidean_max_z_variance = 0.1;
    float euclidean_max_distance = 0.5;
    float regionGrowing_max_degrees = 3.0;
    float regionGrowing_curvature_threshold = 1.0;

    std::vector<std::string> object_label_target = {"pohon", "bunga"};
    std::string map_frame_ = "map";
  };

} // namespace point_cloud_test

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);

  pcl::console::setVerbosityLevel(pcl::console::L_ALWAYS);

  rclcpp::executors::MultiThreadedExecutor executor;
  auto node = std::make_shared<point_cloud_test::BB_PCL_Proc_Node>();
  executor.add_node(node);
  executor.spin();

  rclcpp::shutdown();
  return 0;
}