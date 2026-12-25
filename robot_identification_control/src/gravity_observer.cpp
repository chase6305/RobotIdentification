#include <robot_identification_pinocchio/feedforward.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <pinocchio/parsers/urdf.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
using robot_identification_pinocchio::Feedforward;
using State = sensor_msgs::msg::JointState;
using Flag = std_msgs::msg::Bool;

std::unique_ptr<Feedforward> Load(const std::string& path) {
    if (path.empty()) throw std::invalid_argument("model_path must be a fixed-base URDF");
    pinocchio::Model model;
    pinocchio::urdf::buildModel(path, model);
    model.gravity.linear() = Eigen::Vector3d(0., 0., -9.81);
    return std::make_unique<Feedforward>(model);
}

class GravityObserver : public rclcpp::Node {
public:
    GravityObserver() : Node("gravity_observer") {
        base_ = Load(declare_parameter<std::string>("model_path", ""));
        const auto& model = base_->model();
        const auto path = declare_parameter<std::string>("loaded_model_path", "");
        if (!path.empty()) {
            loaded_ = Load(path);
            if (loaded_->model().names != model.names) {
                throw std::invalid_argument("loaded model must retain joint names and order");
            }
            switch_ = create_subscription<Flag>("payload_attached", 1,
                                                [this](Flag::ConstSharedPtr msg) { attached_ = msg->data; });
        }
        position_.resize(model.nq);
        effort_.resize(model.nv);
        result_.name.assign(model.names.begin() + 1, model.names.end());
        result_.effort.resize(model.nv);
        publisher_ = create_publisher<State>("gravity_effort", 1);
        subscription_ = create_subscription<State>("joint_states", rclcpp::SensorDataQoS().keep_last(1),
                                                   [this](State::ConstSharedPtr input) { Observe(*input); });
    }

private:
    bool MapNames(const std::vector<std::string>& names) {
        if (names.empty()) return false;
        if (names == names_) return true;
        const std::unordered_set<std::string> unique(names.begin(), names.end());
        if (unique.size() != names.size() || unique.count("")) return false;
        std::vector<std::size_t> indices;
        for (const auto& name : result_.name) {
            const auto it = std::find(names.begin(), names.end(), name);
            if (it == names.end()) return false;
            indices.push_back(static_cast<std::size_t>(it - names.begin()));
        }
        names_ = names;
        indices_ = std::move(indices);
        return true;
    }

    void Observe(const State& input) {
        if (input.name.size() != input.position.size() || !MapNames(input.name)) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Incomplete or ambiguous joint state");
            return;
        }
        for (std::size_t i = 0; i < indices_.size(); ++i) position_[i] = input.position[indices_[i]];
        if (!(attached_ ? loaded_ : base_)->Gravity(position_, effort_)) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Invalid gravity input or result");
            return;
        }
        result_.header = input.header;
        std::copy_n(effort_.data(), effort_.size(), result_.effort.begin());
        publisher_->publish(result_);
    }

    bool attached_{false};
    std::unique_ptr<Feedforward> base_, loaded_;
    Eigen::VectorXd position_, effort_;
    State result_;
    std::vector<std::string> names_;
    std::vector<std::size_t> indices_;
    rclcpp::Subscription<Flag>::SharedPtr switch_;
    rclcpp::Subscription<State>::SharedPtr subscription_;
    rclcpp::Publisher<State>::SharedPtr publisher_;
};
}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    try {
        rclcpp::spin(std::make_shared<GravityObserver>());
    } catch (const std::exception& e) {
        RCLCPP_ERROR(rclcpp::get_logger("gravity_observer"), "%s", e.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
