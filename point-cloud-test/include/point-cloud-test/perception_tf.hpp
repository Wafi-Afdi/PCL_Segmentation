#ifndef POINT_CLOUD_TEST__PERCEPTION_TF_HPP_
#define POINT_CLOUD_TEST__PERCEPTION_TF_HPP_

#include <optional>
#include <stdexcept>
#include <string>

#include <Eigen/Geometry>

#include <geometry_msgs/msg/transform.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/header.hpp>
#include <tf2/exceptions.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace point_cloud_test
{

// Look up the body pose and sensor mounting separately. A direct lookup from
// world to the physical sensor would use the original MAVROS body heading.
class PerceptionTf
{
public:
  explicit PerceptionTf(rclcpp::Node &node)
      : node_(node),
        body_frame_(node.declare_parameter<std::string>(
            "perception_tf_parent_frame", "base_link")),
        corrected_frame_(node.declare_parameter<std::string>(
            "perception_tf_child_frame", "zed_perception_base_link")),
        buffer_(node.get_clock()),
        listener_(buffer_)
  {
    if (body_frame_.empty() || corrected_frame_.empty() || body_frame_ == corrected_frame_)
    {
      throw std::invalid_argument("Perception TF requires distinct nonempty body frame IDs");
    }
  }

  std::optional<Eigen::Isometry3d> lookup_sensor_pose(
      const std::string &world_frame,
      const std_msgs::msg::Header &header,
      const std::string &sensor_frame_override)
  {
    const std::string &sensor_frame =
        sensor_frame_override.empty() ? header.frame_id : sensor_frame_override;
    const rclcpp::Time stamp(header.stamp, node_.get_clock()->get_clock_type());

    // An all-zero stamp would request the latest TF, so require capture time.
    if (sensor_frame.empty() || sensor_frame == world_frame || stamp.nanoseconds() == 0)
    {
      RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 5000,
          "Perception TF needs a stamped sensor-local input frame (got '%s' for output '%s')",
          sensor_frame.c_str(), world_frame.c_str());
      return std::nullopt;
    }

    try
    {
      const auto world_from_corrected = as_eigen(buffer_.lookupTransform(
          world_frame, corrected_frame_, stamp).transform);

      if (sensor_frame == body_frame_ || sensor_frame == corrected_frame_)
      {
        return world_from_corrected;
      }

      // Reuse the real sensor extrinsic at the corrected body's origin.
      const auto body_from_sensor = as_eigen(buffer_.lookupTransform(
          body_frame_, sensor_frame, stamp).transform);
      return Eigen::Isometry3d(world_from_corrected * body_from_sensor);
    }
    catch (const tf2::TransformException &error)
    {
      RCLCPP_WARN_THROTTLE(node_.get_logger(), *node_.get_clock(), 5000,
          "Waiting for perception TF at measurement time: %s", error.what());
      return std::nullopt;
    }
  }

private:
  static Eigen::Isometry3d as_eigen(const geometry_msgs::msg::Transform &msg)
  {
    const auto &q = msg.rotation;
    const auto &p = msg.translation;
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.linear() = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
    result.translation() = Eigen::Vector3d(p.x, p.y, p.z);
    return result;
  }

  rclcpp::Node &node_;
  std::string body_frame_;
  std::string corrected_frame_;
  tf2_ros::Buffer buffer_;
  tf2_ros::TransformListener listener_;
};

}  // namespace point_cloud_test

#endif  // POINT_CLOUD_TEST__PERCEPTION_TF_HPP_
