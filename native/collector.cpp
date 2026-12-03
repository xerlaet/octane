// Native collection hot path. Reset distributions remain in development_env.py.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "RocketSim.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <memory>
#include <omp.h>

namespace py = pybind11;
using namespace RocketSim;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Actions = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
constexpr int OBS = 103, FIELDS = 43;
constexpr double DT = 8.0 / 120, GAMMA = .995;
using V = std::array<double, 3>;
V v(Vec x) {
    return {x.x, x.y, x.z};
}
V sub(V a, V b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
double dot(V a, V b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
double norm(V a) {
    return std::sqrt(dot(a, a));
}
double clip(double x, double lo = 0, double hi = 1) {
    return std::clamp(x, lo, hi);
}
Vec vec(const float *p) {
    return {p[0], p[1], p[2]};
}
void put(float *p, Vec x) {
    p[0] = x.x;
    p[1] = x.y;
    p[2] = x.z;
}

// goal_directed_v1: horizontal goal-mouth ray with approximate floor bounces.
struct Shot {
    double quality;
    bool on_target;
    double speed;
};
Shot crossing(V p, V velocity, int attack) {
    const double radius = 91.25, width = 892.755 - radius, height = 642.775 - radius;
    double speed = attack * velocity[1];
    if (speed <= 1)
        return {0, false, 0};
    double time = std::max(0.0, 5120 - attack * p[1]) / speed;
    if (time > 6)
        return {0, false, speed};
    double x = p[0] + velocity[0] * time, z = std::max(p[2], radius), vz = velocity[2],
           remaining = time;
    for (int n = 0; n < 8; n++) {
        double hit = (vz + std::sqrt(vz * vz + 1300 * (z - radius))) / 650;
        if (hit < 1e-6) {
            z = radius;
            break;
        }
        if (remaining <= hit) {
            z += vz * remaining - 325 * remaining * remaining;
            break;
        }
        remaining -= hit;
        vz = -.6 * (vz - 650 * hit);
        z = radius;
        if (vz < 60)
            break;
    }
    double horizontal = clip((width + 350 - std::abs(x)) / 350);
    double vertical = clip((height + 200 - z) / 200);
    return {std::min(speed / 2300, 1.0) * horizontal * vertical / (1 + time / 3),
            std::abs(x) <= width && z <= height, speed};
}
void contact_diagnostics(V p, V before, V after, int attack, bool touched, float *out) {
    auto a = crossing(p, after, attack), own = crossing(p, after, -attack);
    double gain = a.quality - own.quality - crossing(p, before, attack).quality +
                  crossing(p, before, -attack).quality;
    out[0] = touched * a.on_target;
    out[1] = touched * own.on_target;
    out[2] = touched * gain;
    out[3] = touched * a.on_target * a.speed;
    out[4] = touched * (a.speed > 100 && !a.on_target);
}

// Debug/reset transport: pos,vel,angvel,forward,right,up (18), boost,
// wheels(4), demo timer, jumped, held jump, flipped, double jumped, air time,
// jumping,jump time,flip time,flip torque(3),supersonic,boost time,handbrake,
// autoflip,timer,direction,ball touches,is_on_ground (43).
CarState unpack(const float *p) {
    CarState s;
    s.pos = vec(p);
    s.vel = vec(p + 3);
    s.angVel = vec(p + 6);
    s.rotMat = RotMat(vec(p + 9), vec(p + 12), vec(p + 15));
    s.boost = p[18];
    for (int j = 0; j < 4; j++)
        s.wheelsWithContact[j] = p[19 + j] != 0;
    s.demoRespawnTimer = p[23];
    s.isDemoed = p[23] > 0;
    s.hasJumped = p[24];
    s.lastControls.jump = p[25];
    s.hasFlipped = p[26];
    s.hasDoubleJumped = p[27];
    s.airTimeSinceJump = p[28];
    s.isJumping = p[29];
    s.jumpTime = p[30];
    s.flipTime = p[31];
    s.isFlipping = s.hasFlipped && s.flipTime < .65;
    s.flipRelTorque = vec(p + 32);
    s.supersonicTime = p[35];
    s.boostingTime = p[36];
    s.handbrakeVal = p[37];
    s.isAutoFlipping = p[38];
    s.autoFlipTimer = p[39];
    s.autoFlipTorqueScale = p[40];
    s.isOnGround = p[42];
    return s;
}
void pack(float *p, const CarState &s, int touch) {
    put(p, s.pos);
    put(p + 3, s.vel);
    put(p + 6, s.angVel);
    put(p + 9, s.rotMat.forward);
    put(p + 12, s.rotMat.right);
    put(p + 15, s.rotMat.up);
    p[18] = s.boost;
    for (int j = 0; j < 4; j++)
        p[19 + j] = s.wheelsWithContact[j];
    p[23] = s.demoRespawnTimer;
    p[24] = s.hasJumped;
    p[25] = s.lastControls.jump;
    p[26] = s.hasFlipped;
    p[27] = s.hasDoubleJumped;
    p[28] = s.airTimeSinceJump;
    p[29] = s.isJumping;
    p[30] = s.jumpTime;
    p[31] = s.flipTime;
    put(p + 32, s.flipRelTorque);
    p[35] = s.supersonicTime;
    p[36] = s.boostingTime;
    p[37] = s.handbrakeVal;
    p[38] = s.isAutoFlipping;
    p[39] = s.autoFlipTimer;
    p[40] = s.autoFlipTorqueScale;
    p[41] = touch;
    p[42] = s.isOnGround;
}

struct Env {
    std::unique_ptr<Arena> arena;
    Car *cars[2]{};
    CarState state[2];
    std::array<BoostPad *, 34> pads{};
    BallState ball;
    bool goal_directed = false;
    bool hard_deadline = false;
    int max_age = 900;
    float shots[2][5]{};
    int touches[2]{}, age = 0, last_touch = 0, stage = 0;
    std::array<float, 8> previous[2]{};
    double previous_phi = 0, previous_boost[2]{};
    V previous_velocity{};
    Env(const float *locations) : arena(Arena::Create(GameMode::SOCCAR)) {
        MutatorConfig mutators(GameMode::SOCCAR);
        mutators.boostUsedPerSecond = 33.3f;
        arena->SetMutatorConfig(mutators);
        for (int j = 0; j < 34; j++) {
            for (auto *pad : arena->GetBoostPads()) {
                if (std::hypot(pad->config.pos.x - locations[3 * j],
                               pad->config.pos.y - locations[3 * j + 1]) < 5)
                    pads[j] = pad;
            }
            if (!pads[j])
                throw std::runtime_error("Cannot map boost pads");
        }
        cars[0] = arena->AddCar(Team::BLUE);
        cars[1] = arena->AddCar(Team::ORANGE);
        arena->SetBallTouchCallback(
            [](Arena *, Car *car, void *user) {
                auto &e = *static_cast<Env *>(user);
                ++e.touches[car == e.cars[0] ? 0 : 1];
            },
            this);
    }
    void read() {
        ball = arena->ball->GetState();
        for (int i = 0; i < 2; i++)
            state[i] = cars[i]->GetState();
    }
    double phi() const {
        return (norm(sub(v(ball.pos), {0, -5120, 321})) - norm(sub(v(ball.pos), {0, 5120, 321}))) /
               10240;
    }
    void reset(const float *b, const float *c, const float *timers, int new_stage) {
        // Match RLGym: recreate cars to clear contacts, controls and Bullet caches.
        for (auto *car : cars)
            arena->RemoveCar(car);
        for (int i = 0; i < 2; i++)
            cars[i] = arena->AddCar(static_cast<Team>(i));
        BallState bs;
        bs.pos = vec(b);
        bs.vel = vec(b + 3);
        bs.angVel = vec(b + 6);
        arena->ball->SetState(bs);
        for (int i = 0; i < 2; i++) {
            cars[i]->SetState(unpack(c + i * FIELDS));
            previous[i].fill(0);
            touches[i] = 0;
        }
        int j = 0;
        for (auto *pad : pads) {
            BoostPadState ps;
            ps.cooldown = timers[j++];
            pad->SetState(ps);
        }
        age = last_touch = 0;
        stage = new_stage;
        max_age = 900;
        hard_deadline = false;
        read();
        previous_phi = phi();
        previous_velocity = v(ball.vel);
        for (int i = 0; i < 2; i++)
            previous_boost[i] = std::sqrt(state[i].boost / 100.0);
    }
    void observe(int i, float *out) const {
        const auto &s = state[i];
        const auto &o = state[1 - i];
        V axes[] = {v(s.rotMat.forward), v(s.rotMat.right), v(s.rotMat.up)};
        int n = 0;
        auto scalar = [&](double x) { out[n++] = static_cast<float>(x); };
        auto world = [&](V x, V scales) {
            for (int k = 0; k < 3; k++)
                scalar(x[k] * (i && k < 2 ? -1 : 1) / scales[k]);
        };
        auto local = [&](V x, double scale) {
            for (auto a : axes)
                scalar(dot(x, a) / scale);
        };
        world(v(s.pos), {4096, 6000, 2044});
        world(v(s.rotMat.forward), {1, 1, 1});
        world(v(s.rotMat.up), {1, 1, 1});
        local(v(s.vel), 2300);
        local(v(s.angVel), 5.5);
        scalar(s.boost / 100.0);
        int wheels = 0;
        for (bool b : s.wheelsWithContact)
            wheels += b;
        scalar(wheels >= 3);
        scalar(!s.hasDoubleJumped && !s.hasFlipped && s.airTimeSinceJump < 1.25);
        scalar(s.lastControls.jump);
        scalar(s.hasJumped);
        scalar(s.demoRespawnTimer / 3.0);
        auto delta = sub(v(ball.pos), v(s.pos));
        local(delta, 2300);
        local(sub(v(ball.vel), v(s.vel)), 2300);
        local(v(ball.vel), 6000);
        local(v(ball.angVel), 6);
        scalar(norm(delta) / 6000);
        local(sub(v(o.pos), v(s.pos)), 2300);
        local(sub(v(o.vel), v(s.vel)), 2300);
        local(v(o.rotMat.forward), 1);
        local(v(o.rotMat.up), 1);
        scalar(o.boost / 100.0);
        wheels = 0;
        for (bool b : o.wheelsWithContact)
            wheels += b;
        scalar(wheels >= 3);
        scalar(o.demoRespawnTimer / 3.0);
        int attack = i ? -1 : 1;
        V goals[] = {sub({0., double(attack * 5120), 321}, v(s.pos)),
                     sub({0., double(-attack * 5120), 321}, v(s.pos))};
        for (auto g : goals)
            local(g, 6000);
        for (auto g : goals)
            local(g, std::max(norm(g), 1.0));
        for (int j = 0; j < 34; j++)
            scalar(pads[i ? 33 - j : j]->GetState().cooldown / 10.0);
        for (float p : previous[i])
            scalar(p);
    }
    int teacher(int i, const float *table) const {
        const auto &s = state[i];
        double dx = ball.pos.x - s.pos.x, dy = ball.pos.y - s.pos.y;
        double angle = std::atan2(s.rotMat.forward.x * dy - s.rotMat.forward.y * dx,
                                  s.rotMat.forward.x * dx + s.rotMat.forward.y * dy);
        int steer = std::abs(angle) > .1 ? (angle > 0 ? 1 : -1) : 0;
        int boost = std::abs(angle) < .15 && std::hypot(dx, dy) > 1200;
        for (int a = 0; a < 90; a++) {
            const float *p = table + 8 * a;
            if (p[0] == 1 && p[1] == steer && p[2] == 0 && p[3] == steer && p[4] == 0 &&
                p[5] == 0 && p[6] == boost && p[7] == 0)
                return a;
        }
        return 0; // Checked once at construction against the authoritative table.
    }
    bool goal() const {
        return std::abs(ball.pos.y) > 5215.5;
    }
    bool terminal() const {
        return goal() || (hard_deadline && age >= max_age);
    }
    void reward(int i, float *parts) const {
        const auto &s = state[i];
        double attack = i ? -1 : 1;
        V delta = sub(v(ball.pos), v(s.pos));
        double distance = std::max(norm(delta), 1.0);
        double touch = touches[i] > 0;
        V gd = sub({0, attack * 5120, 321}, v(ball.pos));
        double useful = clip(
            dot(sub(v(ball.vel), previous_velocity), gd) / std::max(norm(gd), 1.0) / 2300, -1, 1);
        parts[0] = goal() ? (int(ball.pos.y < 0) == i ? 10 : -10) : 0;
        parts[1] = touch * (stage == 0 ? 1 : .25);
        parts[2] = DT * (stage == 0 ? .75 : .25) * clip(dot(v(s.vel), delta) / distance / 2300);
        parts[3] = DT * (stage == 0 ? .1 : .02) *
                   std::max(0.0, dot(v(s.rotMat.forward), delta) / distance);
        parts[4] = touch * useful * (stage == 0 ? .5 : 2);
        parts[5] =
            attack * (GAMMA * (terminal() ? 0 : phi()) - previous_phi) * (stage == 0 ? 1 : 3);
        parts[6] = .2 * std::max(0.0, std::sqrt(s.boost / 100.0) - previous_boost[i]);
        parts[7] = stage >= 2 ? touch * .5 * clip((s.pos.z - 150) / 1000.0) : 0;
        if (goal_directed) {
            parts[1] = touch * .1;
            parts[2] = DT * .1 * clip(dot(v(s.vel), delta) / distance / 2300);
            parts[4] = 2 * clip(shots[i][2], -1, 1);
        }
        if (s.demoRespawnTimer > 0)
            parts[2] = parts[3] = parts[6] = 0;
    }
    void step(const int64_t *actions, const float *table) {
        touches[0] = touches[1] = 0;
        // Exactly the engine's delay: one old-control tick, then seven new ticks.
        arena->Step(1);
        for (int i = 0; i < 2; i++) {
            const float *p = table + 8 * actions[i];
            CarControls c;
            c.throttle = p[0];
            c.steer = p[1];
            c.pitch = p[2];
            c.yaw = p[3];
            c.roll = p[4];
            c.jump = p[5];
            c.boost = p[6];
            c.handbrake = p[7];
            cars[i]->controls = c;
            std::copy(p, p + 8, previous[i].begin());
        }
        arena->Step(7);
        read();
        ++age;
        if (touches[0] || touches[1])
            last_touch = age;
    }
};

class Pool {
    std::vector<std::unique_ptr<Env>> envs;
    std::array<float, 720> table;
    int threads;

  public:
    Pool(int count, int thread_count, const std::string &meshes, Array actions, Array locations)
        : threads(thread_count) {
        if (count < 1 || thread_count < 1 || actions.ndim() != 2 || actions.shape(0) != 90 ||
            actions.shape(1) != 8 || locations.size() != 102)
            throw std::invalid_argument("Invalid native pool dimensions");
        std::copy(actions.data(), actions.data() + 720, table.begin());
        RocketSim::Init(meshes, true);
        for (int i = 0; i < count; i++)
            envs.push_back(std::make_unique<Env>(locations.data()));
    }
    int size() const {
        return envs.size();
    }
    void reset(int i, Array ball, Array cars, Array pads, int stage) {
        if (i < 0 || i >= size() || ball.size() != 9 || cars.ndim() != 2 || cars.shape(0) != 2 ||
            cars.shape(1) != FIELDS || pads.size() != 34 || stage < 0 || stage > 2)
            throw std::invalid_argument("Invalid reset state");
        for (auto a : {ball, cars, pads})
            for (int j = 0; j < a.size(); j++)
                if (!std::isfinite(a.data()[j]))
                    throw std::invalid_argument("Nonfinite reset state");
        envs[i]->reset(ball.data(), cars.data(), pads.data(), stage);
    }
    py::tuple observe() const {
        Array obs({size() * 2, OBS});
        py::array_t<int64_t> labels(size() * 2);
        for (int e = 0; e < size(); e++)
            for (int i = 0; i < 2; i++) {
                envs[e]->observe(i, obs.mutable_data() + (2 * e + i) * OBS);
                labels.mutable_data()[2 * e + i] = envs[e]->teacher(i, table.data());
            }
        return py::make_tuple(obs, labels);
    }
    py::tuple step(Actions actions) {
        if (actions.ndim() != 1 || actions.size() != size() * 2)
            throw std::invalid_argument("Expected two actions per environment");
        for (int j = 0; j < actions.size(); j++)
            if (actions.data()[j] < 0 || actions.data()[j] >= 90)
                throw std::invalid_argument("Action outside [0,90)");
        Array obs({size() * 2, OBS}), rewards(size() * 2), touch(size() * 2), goals(size() * 2);
        Array components({size() * 2, 8});
        py::array_t<int64_t> labels(size() * 2);
        py::array_t<bool> terminal(size()), ended(size());
        auto *op = obs.mutable_data();
        auto *rp = rewards.mutable_data();
        auto *tp = touch.mutable_data();
        auto *gp = goals.mutable_data();
        auto *cp = components.mutable_data();
        auto *lp = labels.mutable_data();
        auto *term = terminal.mutable_data();
        auto *end = ended.mutable_data();
        const auto *ap = actions.data();
        {
            py::gil_scoped_release release;
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int e = 0; e < size(); e++) {
                auto &env = *envs[e];
                env.step(ap + e * 2, table.data());
                term[e] = env.terminal();
                end[e] = term[e] || env.age - env.last_touch >= 450 || env.age >= env.max_age;
                for (int i = 0; i < 2; i++) {
                    int n = 2 * e + i;
                    env.observe(i, op + n * OBS);
                    lp[n] = env.teacher(i, table.data());
                    contact_diagnostics(v(env.ball.pos), env.previous_velocity, v(env.ball.vel),
                                        i ? -1 : 1, env.touches[i] > 0, env.shots[i]);
                    env.reward(i, cp + n * 8);
                    rp[n] = 0;
                    for (int j = 0; j < 8; j++)
                        rp[n] += cp[n * 8 + j];
                    tp[n] = env.touches[i] > 0;
                    gp[n] = env.goal() && int(env.ball.pos.y < 0) == i;
                    env.previous_boost[i] = std::sqrt(env.state[i].boost / 100.0);
                }
                env.previous_velocity = v(env.ball.vel);
                env.previous_phi = env.terminal() ? 0 : env.phi();
            }
        }
        return py::make_tuple(obs, labels, rewards, terminal, ended, touch, goals, components);
    }
    void set_episode_limit(int i, int limit, bool hard) {
        if (i < 0 || i >= size() || limit < 1 || limit > 900)
            throw std::invalid_argument("Invalid episode limit");
        envs[i]->max_age = limit;
        envs[i]->hard_deadline = hard;
    }
    Array air_contacts() const {
        Array result(size() * 2);
        for (int e = 0; e < size(); e++)
            for (int i = 0; i < 2; i++)
                result.mutable_data()[2 * e + i] = envs[e]->touches[i] > 0 &&
                                                   envs[e]->state[i].pos.z > 70 &&
                                                   envs[e]->ball.pos.z > 180;
        return result;
    }
    void set_goal_directed(bool enabled) {
        for (auto &env : envs)
            env->goal_directed = enabled;
    }
    Array diagnostics() const {
        Array result({size() * 2, 5});
        for (int e = 0; e < size(); e++)
            for (int i = 0; i < 2; i++)
                std::copy(envs[e]->shots[i], envs[e]->shots[i] + 5,
                          result.mutable_data() + (2 * e + i) * 5);
        return result;
    }
    py::tuple state(int i) const {
        if (i < 0 || i >= size())
            throw std::out_of_range("Environment index");
        const auto &env = *envs[i];
        Array ball(9), cars({2, FIELDS}), pads(34);
        put(ball.mutable_data(), env.ball.pos);
        put(ball.mutable_data() + 3, env.ball.vel);
        put(ball.mutable_data() + 6, env.ball.angVel);
        for (int j = 0; j < 2; j++)
            pack(cars.mutable_data() + j * FIELDS, env.state[j], env.touches[j]);
        for (int j = 0; j < 34; j++)
            pads.mutable_data()[j] = env.pads[j]->GetState().cooldown;
        return py::make_tuple(ball, cars, pads, env.age * 8);
    }
};
PYBIND11_MODULE(_native, m) {
    m.attr("shooting_api") = 1;
    m.def("crossing", [](Array p, Array velocity, int attack) {
        if (p.size() != 3 || velocity.size() != 3 || (attack != 1 && attack != -1))
            throw std::invalid_argument("Expected 3-vectors and attack +/-1");
        auto result = crossing(v(vec(p.data())), v(vec(velocity.data())), attack);
        return py::make_tuple(result.quality, result.on_target, result.speed);
    });
    m.attr("rocketsim_source") = "2da51b1dac7b8127127613a5ff30e490bdd70dd8";
    py::class_<Pool>(m, "Pool")
        .def(py::init<int, int, const std::string &, Array, Array>())
        .def("reset", &Pool::reset)
        .def("observe", &Pool::observe)
        .def("step", &Pool::step)
        .def("state", &Pool::state)
        .def("set_goal_directed", &Pool::set_goal_directed)
        .def("diagnostics", &Pool::diagnostics)
        .def("set_episode_limit", &Pool::set_episode_limit)
        .def("air_contacts", &Pool::air_contacts);
}
