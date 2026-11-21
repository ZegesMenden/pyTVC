#pragma once

#include "pytvc/config.hpp"
#include "pytvc/math.hpp"

namespace pytvc {

class RigidBody {
public:
    RigidBody() = default;

    RigidBody(
        Scalar mass,
        const Vec3& inertia,
        const Vec3& position,
        const Vec3& velocity,
        const Quat& rotation,
        const Vec3& rot_vel)
        : mass_(mass),
          inv_mass_(mass > Scalar(0) ? Scalar(1) / mass : Scalar(0)),
          inertia_(inertia),
          position_(position),
          velocity_(velocity),
          rotation_(rotation.normalized()),
          rot_vel_(rot_vel) {}

    Scalar mass() const { return mass_; }
    Scalar inv_mass() const { return inv_mass_; }
    const Vec3& inertia() const { return inertia_; }
    const Vec3& position() const { return position_; }
    const Vec3& velocity() const { return velocity_; }
    const Quat& rotation() const { return rotation_; }
    const Vec3& rot_vel() const { return rot_vel_; }
    const Vec3& accel() const { return last_accel_; }

    Vec3& position() { return position_; }
    Vec3& inertia() { return inertia_; }
    Vec3& velocity() { return velocity_; }
    Quat& rotation() { return rotation_; }
    Vec3& rot_vel() { return rot_vel_; }

    Status set_mass(Scalar mass) {
        if (!scalar_isfinite(mass) || mass <= Scalar(0)) {
            return Status::invalid_argument;
        }
        mass_ = mass;
        inv_mass_ = Scalar(1) / mass;
        return Status::ok;
    }

    Status set_inertia(const Vec3& inertia) {
        if (!inertia.finite() || inertia.x <= Scalar(0) || inertia.y <= Scalar(0) || inertia.z <= Scalar(0)) {
            return Status::invalid_argument;
        }
        inertia_ = inertia;
        return Status::ok;
    }

    void apply_torque(const Vec3& torque) {
        torque_ += torque;
    }

    void apply_local_torque(const Vec3& torque) {
        const Vec3 world_torque = rotation_.rotate(torque);
        apply_torque(world_torque);
    }

    void apply_force(const Vec3& force, const Vec3& position) {
        accel_.x += force.x * inv_mass_;
        accel_.y += force.y * inv_mass_;
        accel_.z += force.z * inv_mass_;

        const Vec3 torque = position.cross(force);
        torque_ += torque;
    }

    void apply_local_force(const Vec3& force, const Vec3& position) {
        const Vec3 world_force = rotation_.rotate(force);
        accel_.x += world_force.x * inv_mass_;
        accel_.y += world_force.y * inv_mass_;
        accel_.z += world_force.z * inv_mass_;

        const Vec3 local_torque = position.cross(force);
        const Vec3 world_torque = rotation_.rotate(local_torque);
        torque_ += world_torque;
    }

    void clamp_ground_acceleration() {
        if (accel_.x < Scalar(0)) {
            accel_.x = Scalar(0);
        }
    }

    Status validate() const {
        if (!scalar_isfinite(mass_) || mass_ <= Scalar(0) || !inertia_.finite()
            || inertia_.x <= Scalar(0) || inertia_.y <= Scalar(0) || inertia_.z <= Scalar(0)) {
            return Status::invalid_argument;
        }
        if (!position_.finite() || !velocity_.finite() || !rotation_.finite()
            || !rot_vel_.finite() || !accel_.finite() || !torque_.finite()) {
            return Status::non_finite;
        }
        return Status::ok;
    }

    Status update(Scalar dt) {
        if (!scalar_isfinite(dt) || dt <= Scalar(0)) return Status::invalid_argument;
        const Status state_status = validate();
        if (!ok(state_status)) return state_status;
        // Principal inertias are in the body frame; angular velocity and
        // accumulated torque are in the world frame. Evaluate at step start.
        const Quat inverse_rotation = rotation_.conjugate();
        const Vec3 omega_body = inverse_rotation.rotate(rot_vel_);
        const Vec3 torque_body = inverse_rotation.rotate(torque_);
        const Vec3 momentum_body = inertia_ * omega_body;
        const Vec3 alpha_body = (torque_body - omega_body.cross(momentum_body)) / inertia_;
        const Vec3 alpha_world = rotation_.rotate(alpha_body);

        velocity_.x += accel_.x * dt;
        velocity_.y += accel_.y * dt;
        velocity_.z += accel_.z * dt;

        position_.x += velocity_.x * dt;
        position_.y += velocity_.y * dt;
        position_.z += velocity_.z * dt;

        const Scalar wx = rot_vel_.x;
        const Scalar wy = rot_vel_.y;
        const Scalar wz = rot_vel_.z;
        const Scalar wmag2 = wx * wx + wy * wy + wz * wz;

        if (wmag2 > Scalar(0)) {
            const Scalar wmag = scalar_sqrt(wmag2);
            const Scalar inv = Scalar(1) / wmag;
            const Quat dq = Quat::from_axis_angle({wx * inv, wy * inv, wz * inv}, wmag * dt);
            rotation_ = (dq * rotation_).normalized();
        }

        rot_vel_.x += alpha_world.x * dt;
        rot_vel_.y += alpha_world.y * dt;
        rot_vel_.z += alpha_world.z * dt;

        last_accel_ = accel_;
        torque_.zero();
        accel_.zero();
        return Status::ok;
    }

private:
    Scalar mass_ = Scalar(1);
    Scalar inv_mass_ = Scalar(1);
    Vec3 inertia_{Scalar(1), Scalar(1), Scalar(1)};
    Vec3 position_{};
    Vec3 velocity_{};
    Quat rotation_{};
    Vec3 rot_vel_{};
    Vec3 torque_{};
    Vec3 accel_{};
    Vec3 last_accel_{};
};

}  // namespace pytvc
