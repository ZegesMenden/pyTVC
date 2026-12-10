#pragma once

// Host-only capture: observes state after stepping; never advances physics.
#include <functional>
#include <vector>
#include <pybind11/numpy.h>

class TelemetryCapturePlan {
    using Scalar = pytvc::Scalar;
    using Vec3 = pytvc::Vec3;
    using SpinCan = pytvc::SpinCan<16>;
    struct Flow { const pytvc::Fin* fin; const pytvc::RigidBody* body; };
    std::vector<std::function<void(double*)>> writers_;
    std::vector<Flow> flows_;
    std::vector<bool> occupied_;

    void reserve(std::size_t offset, std::size_t count) {
        if (offset > occupied_.size() || count > occupied_.size() - offset)
            throw py::value_error("capture span is outside the schema");
        for (std::size_t i = offset; i < offset + count; ++i)
            if (occupied_[i]) throw py::value_error("capture spans overlap");
        for (std::size_t i = offset; i < offset + count; ++i) occupied_[i] = true;
    }
    static void vector(double*& p, const Vec3& v) {
        *p++ = v.x; *p++ = v.y; *p++ = v.z;
    }
    static void actor(double*& p, const pytvc::Actor& a) {
        vector(p, a.force()); vector(p, a.torque()); *p++ = a.mass();
    }
    static double degrees(Scalar value) {
        // Match the existing multiply-then-divide conversion, not a cached ratio.
        return value * 180.0 / pytvc::kPi;
    }

public:
    explicit TelemetryCapturePlan(std::size_t width) : occupied_(width, false) {
        if (!width) throw py::value_error("capture schema must not be empty");
    }
    void add_body(const pytvc::RigidBody& b, std::size_t offset) {
        reserve(offset, 23);
        writers_.push_back([&b, offset](double* row) {
            double* p = row + offset;
            vector(p, b.position()); vector(p, b.velocity()); vector(p, b.accel());
            const auto& q = b.rotation();
            *p++ = q.w; *p++ = q.x; *p++ = q.y; *p++ = q.z;
            const auto euler = q.to_euler();
            vector(p, euler); vector(p, b.rot_vel()); *p++ = b.mass();
            const auto point = q.conjugate().rotate({1, 0, 0});
            *p++ = degrees(euler.x);
            *p++ = degrees(pytvc::scalar_atan2(pytvc::clamp(-point.z, Scalar(-1), Scalar(1)),
                                             pytvc::clamp(point.x, Scalar(-1), Scalar(1))));
            *p++ = degrees(pytvc::scalar_atan2(pytvc::clamp(point.y, Scalar(-1), Scalar(1)),
                                             pytvc::clamp(point.x, Scalar(-1), Scalar(1))));
        });
    }
    void add_actor(const pytvc::Actor& a, std::size_t offset) {
        reserve(offset, 7);
        writers_.push_back([&a, offset](double* row) { auto p = row + offset; actor(p, a); });
    }
    void add_fin(const pytvc::Fin& f, std::size_t offset) {
        reserve(offset, 14);
        writers_.push_back([&f, offset](double* row) {
            auto p = row + offset; actor(p, f); *p++ = degrees(f.angle());
            vector(p, f.last_lift_body()); vector(p, f.last_drag_body());
        });
    }
    void add_fin_angle(const pytvc::Fin& f, std::size_t offset) {
        reserve(offset, 1);
        writers_.push_back([&f, offset](double* row) { row[offset] = degrees(f.angle()); });
    }
    void add_spin(const SpinCan& s, std::size_t offset) {
        reserve(offset, 2);
        writers_.push_back([&s, offset](double* row) {
            row[offset] = degrees(s.relative_angle()); row[offset + 1] = degrees(s.relative_rate());
        });
    }
    void add_aero_body(const pytvc::RocketBody& b, std::size_t offset) {
        reserve(offset, 13);
        writers_.push_back([&b, offset](double* row) {
            auto p = row + offset; actor(p, b); vector(p, b.lift()); vector(p, b.drag());
        });
    }
    void add_flow(const pytvc::Fin& f, const pytvc::RigidBody& b) { flows_.push_back({&f, &b}); }

    void capture(py::array_t<double, py::array::c_style> row,
                 py::array_t<double, py::array::c_style> flow) const {
        if (row.ndim() != 1 || row.size() != static_cast<py::ssize_t>(occupied_.size()) || !row.writeable())
            throw py::value_error("capture requires a writable contiguous float64 schema row");
        if (flow.ndim() != 1 || flow.size() != static_cast<py::ssize_t>(2 * flows_.size()) || !flow.writeable())
            throw py::value_error("flow buffer must contain two float64 values per registered fin");
        auto* data = row.mutable_data();
        for (const auto& writer : writers_) writer(data);
        auto* values = flow.mutable_data();
        for (const auto& entry : flows_) {
            const auto inverse = entry.body->rotation().conjugate();
            const auto velocity = inverse.rotate(entry.body->velocity())
                + inverse.rotate(entry.body->rot_vel()).cross(entry.fin->position());
            const auto local = entry.fin->rotation_body().conjugate().rotate(velocity);
            const auto speed = local.len();
            *values++ = speed <= 0 ? 0 : pytvc::scalar_atan2(-local.z, local.x);
            *values++ = speed <= 0 ? 0 : speed;
        }
    }
};

inline void bind_telemetry_capture(py::module_& m) {
    py::class_<TelemetryCapturePlan>(m, "TelemetryCapturePlan")
        .def(py::init<std::size_t>())
        .def("add_body", &TelemetryCapturePlan::add_body, py::keep_alive<1, 2>())
        .def("add_actor", &TelemetryCapturePlan::add_actor, py::keep_alive<1, 2>())
        .def("add_fin", &TelemetryCapturePlan::add_fin, py::keep_alive<1, 2>())
        .def("add_fin_angle", &TelemetryCapturePlan::add_fin_angle, py::keep_alive<1, 2>())
        .def("add_spin", &TelemetryCapturePlan::add_spin, py::keep_alive<1, 2>())
        .def("add_aero_body", &TelemetryCapturePlan::add_aero_body, py::keep_alive<1, 2>())
        .def("add_flow", &TelemetryCapturePlan::add_flow, py::keep_alive<1, 2>(), py::keep_alive<1, 3>())
        .def("capture", &TelemetryCapturePlan::capture,
             py::arg("row").noconvert(), py::arg("flow").noconvert());
}
