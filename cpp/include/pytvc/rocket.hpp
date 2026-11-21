#pragma once

#include <cstddef>

#include "pytvc/actor.hpp"
#include "pytvc/fixed_vector.hpp"
#include "pytvc/rigid_body.hpp"
#include "pytvc/telemetry.hpp"

namespace pytvc {

struct ActorMount {
    Actor* actor = nullptr;
    Vec3 position{};
};

template <std::size_t MaxActors>
class Rocket {
public:
    Rocket() = default;

    Rocket(
        Scalar dry_mass,
        const Vec3& inertia,
        const Vec3& position,
        const Vec3& velocity,
        const Quat& rotation,
        const Vec3& rot_vel)
        : dry_mass_(dry_mass),
          body_(dry_mass, inertia, position, velocity, rotation, rot_vel) {}

    Scalar time() const { return time_; }
    Status set_time(Scalar time) {
        if (!scalar_isfinite(time) || time < Scalar(0)) return Status::invalid_argument;
        time_ = time;
        return Status::ok;
    }
    Scalar dry_mass() const { return dry_mass_; }
    RigidBody& rigid_body() { return body_; }
    const RigidBody& rigid_body() const { return body_; }

    Status set_dry_mass(Scalar dry_mass) {
        if (!scalar_isfinite(dry_mass) || dry_mass <= Scalar(0)) {
            return Status::invalid_argument;
        }
        dry_mass_ = dry_mass;
        return Status::ok;
    }

    Status add_actor(Actor* actor, const Vec3& position = {}) {
        if (actor == nullptr) {
            return Status::invalid_argument;
        }
        for (const auto& mount : actors_) {
            if (mount.actor == actor) {
                return Status::ok;
            }
        }
        return actors_.push_back({actor, position});
    }

    std::size_t actor_count() const {
        return actors_.size();
    }

    Status step(Scalar dt, TelemetrySink* telemetry = nullptr) {
        if (!scalar_isfinite(dt) || dt <= Scalar(0)) {
            return Status::invalid_argument;
        }
        const Status state_status = body_.validate();
        if (!ok(state_status)) return state_status;

        time_ += dt;

        Scalar actor_mass = Scalar(0);
        for (auto& mount : actors_) {
            mount.actor->update(body_, time_);
            const Scalar mass = mount.actor->mass();
            if (!scalar_isfinite(mass)) return Status::non_finite;
            actor_mass += mass;
        }

        const Status mass_status = body_.set_mass(dry_mass_ + actor_mass);
        if (!ok(mass_status)) return mass_status;

        for (auto& mount : actors_) {
            const Vec3 force = mount.actor->force();
            const Vec3 torque = mount.actor->torque();
            if (!force.finite() || !torque.finite()) return Status::non_finite;
            body_.apply_local_force(force, mount.position);
            body_.apply_local_torque(torque);
        }

        body_.apply_force({kGravity * body_.mass(), Scalar(0), Scalar(0)}, {});

        if (body_.position().x <= Scalar(0)) {
            body_.position().x = Scalar(0);
            body_.velocity() = {};
            body_.clamp_ground_acceleration();
        }

        const Status update_status = body_.update(dt);
        if (!ok(update_status)) return update_status;

        if (telemetry != nullptr) {
            telemetry->record({
                time_,
                body_.position(),
                body_.velocity(),
                body_.accel(),
                body_.rotation(),
                body_.rot_vel(),
                body_.mass(),
            });
        }

        return Status::ok;
    }

private:
    Scalar dry_mass_ = Scalar(1);
    Scalar time_ = Scalar(0);
    RigidBody body_{};
    FixedVector<ActorMount, MaxActors> actors_{};
};

}  // namespace pytvc
