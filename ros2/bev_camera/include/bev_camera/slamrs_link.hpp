// COPIED from slamrs-vio (github.com/TaoWangRUB/slamrs-vio), link/cpp/slamrs_link.hpp at 4c3b38e.
// Change it there and copy it again: the two ends must speak the same wire format, and
// that repo holds the checks (link_tool selftest, the byte-for-byte replay comparison).
//
// slamrs_link.hpp - the rig's side of the slamrs-vio live link, wire format version 1.
//
// One header, POSIX and the standard library only (C++14). A capture node hands a Sender its
// frames, an IMU node its samples; a thread owned by the Sender connects to `slamrs-lc live`,
// writes what is queued and reconnects when the peer goes away. The caller never waits on
// the socket: when the queue is full the oldest message is dropped and counted, and the gap
// in the sequence numbers tells the receiver. A Subscriber reads the poses that come back.
//
// The format is docs/live-link.md in slamrs-vio; rust/slamrs-lc/src/link.rs is the other end.
//
//    0  u32  magic    "SRLK"
//    4  u16  version  1
//    6  u16  kind     1 HELLO  2 IMU  3 FRAME  4 POSE  5 END
//    8  u32  len      payload bytes
//   12  u32  aux      FRAME: camera index | scale << 16; otherwise 0
//   16  i64  t_ns     the sample's or frame's own stamp
//   24  u64  seq      counts every message the sender produced, sent or dropped
//
// Everything is little-endian. Stamps of all sources must be on one clock.
#pragma once

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <deque>
#include <string>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#define SLAMRS_LINK_NEON 1
#endif

namespace slamrs_link {

constexpr uint16_t kVersion = 1;
constexpr size_t kHeaderLen = 32;
constexpr size_t kImuPayload = 48;
constexpr size_t kPosePayload = 152;
constexpr const char* kDefaultEndpoint = "tcp:127.0.0.1:47800";
enum Kind : uint16_t { kHello = 1, kImu = 2, kFrame = 3, kPose = 4, kEnd = 5 };

namespace detail {

inline void put16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}
inline void put32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
inline void put64(uint8_t* p, uint64_t v) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
inline void putf64(uint8_t* p, double v) {
  uint64_t u;
  std::memcpy(&u, &v, sizeof u);
  put64(p, u);
}
inline uint16_t get16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
inline uint32_t get32(const uint8_t* p) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
  return v;
}
inline uint64_t get64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}
inline double getf64(const uint8_t* p) {
  const uint64_t u = get64(p);
  double v;
  std::memcpy(&v, &u, sizeof v);
  return v;
}
inline float getf32(const uint8_t* p) {
  const uint32_t u = get32(p);
  float v;
  std::memcpy(&v, &u, sizeof v);
  return v;
}

inline void put_header(uint8_t* p, uint16_t kind, uint32_t len, uint32_t aux, int64_t t_ns,
                       uint64_t seq) {
  p[0] = 'S'; p[1] = 'R'; p[2] = 'L'; p[3] = 'K';
  put16(p + 4, kVersion);
  put16(p + 6, kind);
  put32(p + 8, len);
  put32(p + 12, aux);
  put64(p + 16, static_cast<uint64_t>(t_ns));
  put64(p + 24, seq);
}

struct Endpoint {
  enum Type { kTcp, kUnix, kAbstract } type = kTcp;
  std::string host, port, path;
};

// tcp:HOST:PORT, unix:/PATH, or unix:@NAME for a Linux abstract socket.
inline bool parse_endpoint(const std::string& s, Endpoint* e) {
  if (s.compare(0, 4, "tcp:") == 0) {
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos || colon <= 4 || colon + 1 >= s.size()) return false;
    e->type = Endpoint::kTcp;
    e->host = s.substr(4, colon - 4);
    e->port = s.substr(colon + 1);
    return true;
  }
  if (s.compare(0, 6, "unix:@") == 0 && s.size() > 6) {
    e->type = Endpoint::kAbstract;
    e->path = s.substr(6);
    return true;
  }
  if (s.compare(0, 5, "unix:") == 0 && s.size() > 5) {
    e->type = Endpoint::kUnix;
    e->path = s.substr(5);
    return true;
  }
  return false;
}

inline bool connect_within(int fd, const sockaddr* sa, socklen_t len, int timeout_ms) {
  const int flags = fcntl(fd, F_GETFL, 0);
  fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  bool ok = ::connect(fd, sa, len) == 0;
  if (!ok && errno == EINPROGRESS) {
    pollfd p{fd, POLLOUT, 0};
    if (::poll(&p, 1, timeout_ms) == 1) {
      int err = 0;
      socklen_t n = sizeof err;
      ok = getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &n) == 0 && err == 0;
    }
  }
  fcntl(fd, F_SETFL, flags);
  return ok;
}

// A connected socket, or -1. Never waits longer than timeout_ms per address.
inline int connect_endpoint(const Endpoint& e, int timeout_ms) {
  int fd = -1;
  if (e.type == Endpoint::kTcp) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    if (getaddrinfo(e.host.c_str(), e.port.c_str(), &hints, &res) != 0) return -1;
    for (addrinfo* a = res; a != nullptr; a = a->ai_next) {
      fd = ::socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, a->ai_protocol);
      if (fd < 0) continue;
      if (connect_within(fd, a->ai_addr, a->ai_addrlen, timeout_ms)) break;
      ::close(fd);
      fd = -1;
    }
    freeaddrinfo(res);
    if (fd >= 0) {
      const int one = 1;
      setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    }
  } else {
    sockaddr_un sa{};
    sa.sun_family = AF_UNIX;
    socklen_t len = sizeof sa;
    if (e.type == Endpoint::kAbstract) {
      if (e.path.size() + 1 > sizeof sa.sun_path) return -1;
      std::memcpy(sa.sun_path + 1, e.path.data(), e.path.size());  // sun_path[0] stays 0
      len = static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + 1 + e.path.size());
    } else {
      if (e.path.size() >= sizeof sa.sun_path) return -1;
      std::memcpy(sa.sun_path, e.path.c_str(), e.path.size() + 1);
    }
    fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    if (!connect_within(fd, reinterpret_cast<const sockaddr*>(&sa), len, timeout_ms)) {
      ::close(fd);
      return -1;
    }
  }
  return fd;
}

inline int64_t now_ms() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return static_cast<int64_t>(t.tv_sec) * 1000 + t.tv_nsec / 1000000;
}

inline bool write_all(int fd, const uint8_t* p, size_t n) {
  while (n > 0) {
    const ssize_t r = ::send(fd, p, n, MSG_NOSIGNAL);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;  // the peer is gone, or took longer than the send timeout
    }
    p += r;
    n -= static_cast<size_t>(r);
  }
  return true;
}

// False on end of stream, an error, or when timeout_ms pass without a byte (-1 = wait).
inline bool read_all(int fd, uint8_t* p, size_t n, int timeout_ms) {
  while (n > 0) {
    pollfd pf{fd, POLLIN, 0};
    const int rc = ::poll(&pf, 1, timeout_ms);
    if (rc < 0 && errno == EINTR) continue;
    if (rc <= 0) return false;
    const ssize_t r = ::recv(fd, p, n, 0);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    p += r;
    n -= static_cast<size_t>(r);
  }
  return true;
}

inline bool send_hello(int fd, const char* role, const std::string& name,
                       const std::string& clock) {
  const std::string text = std::string("role=") + role + " name=" + name + " clock=" + clock;
  std::vector<uint8_t> m(kHeaderLen + text.size());
  put_header(m.data(), kHello, static_cast<uint32_t>(text.size()), 0, 0, 0);
  std::memcpy(m.data() + kHeaderLen, text.data(), text.size());
  return write_all(fd, m.data(), m.size());
}

// A mutex that lends its holder the priority of whoever waits for it. The IMU loop runs
// SCHED_FIFO and the sender thread does not; without this the loop could wait behind the
// scheduler for a thread that was preempted with the queue locked.
class Mutex {
 public:
  Mutex() {
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_setprotocol(&a, PTHREAD_PRIO_INHERIT);
    pthread_mutex_init(&m_, &a);
    pthread_mutexattr_destroy(&a);
  }
  ~Mutex() { pthread_mutex_destroy(&m_); }
  Mutex(const Mutex&) = delete;
  Mutex& operator=(const Mutex&) = delete;
  void lock() { pthread_mutex_lock(&m_); }
  void unlock() { pthread_mutex_unlock(&m_); }
  pthread_mutex_t* native() { return &m_; }

 private:
  pthread_mutex_t m_;
};

class Lock {
 public:
  explicit Lock(Mutex& m) : m_(m) { m_.lock(); }
  ~Lock() { m_.unlock(); }
  Lock(const Lock&) = delete;
  Lock& operator=(const Lock&) = delete;

 private:
  Mutex& m_;
};

class Cond {
 public:
  Cond() {
    pthread_condattr_t a;
    pthread_condattr_init(&a);
    pthread_condattr_setclock(&a, CLOCK_MONOTONIC);
    pthread_cond_init(&c_, &a);
    pthread_condattr_destroy(&a);
  }
  ~Cond() { pthread_cond_destroy(&c_); }
  Cond(const Cond&) = delete;
  Cond& operator=(const Cond&) = delete;
  void wait(Mutex& m) { pthread_cond_wait(&c_, m.native()); }
  // False when ms passed without a wake-up.
  bool wait_ms(Mutex& m, int ms) {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    t.tv_sec += ms / 1000;
    t.tv_nsec += static_cast<long>(ms % 1000) * 1000000L;
    if (t.tv_nsec >= 1000000000L) {
      t.tv_sec += 1;
      t.tv_nsec -= 1000000000L;
    }
    return pthread_cond_timedwait(&c_, m.native(), &t) == 0;
  }
  void notify_one() { pthread_cond_signal(&c_); }
  void notify_all() { pthread_cond_broadcast(&c_); }

 private:
  pthread_cond_t c_;
};

}  // namespace detail

// One output row from two input rows: the rounded mean of each 2x2 block,
// (a + b + c + d + 2) >> 2 - what `slamrs-lc replay` does to a logged frame, to the bit.
inline void halve_row(const uint8_t* r0, const uint8_t* r1, uint8_t* out, size_t out_width) {
  size_t x = 0;
#ifdef SLAMRS_LINK_NEON
  for (; x + 8 <= out_width; x += 8) {
    uint16x8_t s = vpaddlq_u8(vld1q_u8(r0 + 2 * x));  // a + b of each block
    s = vpadalq_u8(s, vld1q_u8(r1 + 2 * x));          // + c + d
    vst1_u8(out + x, vrshrn_n_u16(s, 2));             // (s + 2) >> 2
  }
#endif
  for (; x < out_width; ++x)
    out[x] = static_cast<uint8_t>(
        (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2);
}

// The same without NEON, for checking one against the other.
inline void halve_row_scalar(const uint8_t* r0, const uint8_t* r1, uint8_t* out,
                             size_t out_width) {
  for (size_t x = 0; x < out_width; ++x)
    out[x] = static_cast<uint8_t>(
        (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2);
}

struct Options {
  std::string endpoint = kDefaultEndpoint;
  // Who this is, for the receiver's log: "argus_capture", "imu".
  std::string name = "source";
  // The clock the stamps are on. All sources of one `live` must share it.
  std::string clock = "monotonic";
  // Messages kept while the socket is busy or down. Beyond it the oldest is dropped.
  // A camera wants about two sets (stale frames are worth nothing), an IMU a second or two.
  size_t max_queue = 64;
  // Never drop: hold the caller instead. For playing a log, not for a rig.
  bool block_when_full = false;
  int reconnect_ms = 500;
  int send_timeout_ms = 2000;
};

struct Stats {
  uint64_t produced = 0;   // messages handed to the sender
  uint64_t sent = 0;       // written to the socket
  uint64_t dropped = 0;    // produced and not sent: queue full, or the socket failed mid-write
  uint64_t connects = 0;   // 1 after the first connection; more means the peer went away
  bool connected = false;
  size_t queued = 0;
  size_t max_queued = 0;   // deepest the queue has been since the last stats()
};

class Sender {
 public:
  explicit Sender(Options o) : o_(std::move(o)) {
    valid_ = detail::parse_endpoint(o_.endpoint, &ep_);
    if (o_.max_queue < 1) o_.max_queue = 1;
    if (valid_) started_ = pthread_create(&thread_, nullptr, &Sender::entry, this) == 0;
  }

  ~Sender() {
    {
      detail::Lock lk(mu_);
      stop_ = true;
    }
    work_.notify_all();
    space_.notify_all();
    if (started_) pthread_join(thread_, nullptr);
  }

  Sender(const Sender&) = delete;
  Sender& operator=(const Sender&) = delete;

  // False when the endpoint string was not understood; nothing is ever sent then.
  bool valid() const { return valid_ && started_; }
  const std::string& endpoint() const { return o_.endpoint; }

  // One IMU sample: accelerometer in m/s2, gyro in rad/s, both in the sensor's frame.
  void imu(int64_t t_ns, const double acc[3], const double gyr[3]) {
    std::vector<uint8_t> m = take(kHeaderLen + kImuPayload);
    detail::put_header(m.data(), kImu, kImuPayload, 0, t_ns, 0);
    for (int k = 0; k < 3; ++k) {
      detail::putf64(m.data() + kHeaderLen + 8 * k, acc[k]);
      detail::putf64(m.data() + kHeaderLen + 24 + 8 * k, gyr[k]);
    }
    enqueue(std::move(m));
  }

  // One camera's mono8 frame, halved here: `src` holds `height` rows, `pitch` bytes apart,
  // of which the first `width` are pixels. This is what the VIO's calibration expects.
  void frame_halved(unsigned cam, int64_t t_ns, const uint8_t* src, size_t pitch,
                    uint32_t width, uint32_t height) {
    const uint32_t ow = width / 2, oh = height / 2;
    std::vector<uint8_t> m = take(kHeaderLen + 8 + static_cast<size_t>(ow) * oh);
    uint8_t* px = frame_head(m.data(), cam, 2, t_ns, ow, oh);
    for (uint32_t y = 0; y < oh; ++y)
      halve_row(src + static_cast<size_t>(2 * y) * pitch,
                src + static_cast<size_t>(2 * y + 1) * pitch, px + static_cast<size_t>(y) * ow,
                ow);
    enqueue(std::move(m));
  }

  // One camera's mono8 frame as it is; `scale` says how far it was already downscaled.
  void frame(unsigned cam, unsigned scale, int64_t t_ns, const uint8_t* src, size_t pitch,
             uint32_t width, uint32_t height) {
    std::vector<uint8_t> m = take(kHeaderLen + 8 + static_cast<size_t>(width) * height);
    uint8_t* px = frame_head(m.data(), cam, scale, t_ns, width, height);
    for (uint32_t y = 0; y < height; ++y)
      std::memcpy(px + static_cast<size_t>(y) * width, src + static_cast<size_t>(y) * pitch,
                  width);
    enqueue(std::move(m));
  }

  // The stream is over: a log player says so, a rig never does.
  void end() {
    std::vector<uint8_t> m = take(kHeaderLen);
    detail::put_header(m.data(), kEnd, 0, 0, 0, 0);
    enqueue(std::move(m));
  }

  // Wait until everything queued has been written. False when timeout_ms passed first.
  bool drain(int timeout_ms) {
    const int64_t until = detail::now_ms() + timeout_ms;
    detail::Lock lk(mu_);
    while (!q_.empty() || in_flight_) {
      if (detail::now_ms() >= until) return false;
      space_.wait_ms(mu_, 50);
    }
    return true;
  }

  Stats stats() {
    detail::Lock lk(mu_);
    Stats s = stats_;
    s.queued = q_.size();
    stats_.max_queued = q_.size();
    return s;
  }

 private:
  static uint8_t* frame_head(uint8_t* m, unsigned cam, unsigned scale, int64_t t_ns,
                             uint32_t width, uint32_t height) {
    const uint32_t len = 8 + width * height;
    detail::put_header(m, kFrame, len, (cam & 0xffffu) | ((scale & 0xffffu) << 16), t_ns, 0);
    detail::put32(m + kHeaderLen, width);
    detail::put32(m + kHeaderLen + 4, height);
    return m + kHeaderLen + 8;
  }

  // A buffer of n bytes, from the pool when it has one: no allocation in steady state.
  std::vector<uint8_t> take(size_t n) {
    std::vector<uint8_t> b;
    {
      detail::Lock lk(mu_);
      if (!pool_.empty()) {
        b = std::move(pool_.back());
        pool_.pop_back();
      }
    }
    b.resize(n);
    return b;
  }

  void enqueue(std::vector<uint8_t> m) {
    {
      detail::Lock lk(mu_);
      detail::put64(m.data() + 24, ++stats_.produced);  // the sequence number
      if (!valid() || stop_) {
        ++stats_.dropped;
        return;
      }
      while (q_.size() >= o_.max_queue) {
        if (o_.block_when_full) {
          space_.wait(mu_);
          if (stop_) return;
          continue;
        }
        recycle(std::move(q_.front()));
        q_.pop_front();
        ++stats_.dropped;
      }
      q_.push_back(std::move(m));
      if (q_.size() > stats_.max_queued) stats_.max_queued = q_.size();
    }
    work_.notify_one();
  }

  // Call with mu_ held.
  void recycle(std::vector<uint8_t> b) {
    if (pool_.size() < o_.max_queue + 2) pool_.push_back(std::move(b));
  }

  static void* entry(void* self) {
    static_cast<Sender*>(self)->run();
    return nullptr;
  }

  void run() {
    // Created from a SCHED_FIFO thread this one would inherit its class; it must not.
    sched_param sp{};
    pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp);
#ifdef __linux__
    pthread_setname_np(pthread_self(), "slamrs-link");
#endif
    int fd = -1;
    for (;;) {
      if (fd < 0) {
        {
          detail::Lock lk(mu_);
          if (stop_) break;
        }
        fd = detail::connect_endpoint(ep_, 1000);
        if (fd >= 0) {
          timeval tv{o_.send_timeout_ms / 1000, (o_.send_timeout_ms % 1000) * 1000};
          setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
          const int buf = 4 << 20;  // room for two sets of halved frames
          setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof buf);
          if (!detail::send_hello(fd, "source", o_.name, o_.clock)) {
            ::close(fd);
            fd = -1;
          }
        }
        detail::Lock lk(mu_);
        stats_.connected = fd >= 0;
        if (fd >= 0) {
          ++stats_.connects;
        } else {
          // every new message wakes work_: wait out the whole pause regardless
          const int64_t until = detail::now_ms() + o_.reconnect_ms;
          for (int64_t left = o_.reconnect_ms; !stop_ && left > 0; left = until - detail::now_ms())
            work_.wait_ms(mu_, static_cast<int>(left));
          continue;
        }
      }
      std::vector<uint8_t> m;
      {
        detail::Lock lk(mu_);
        while (q_.empty() && !stop_) work_.wait(mu_);
        if (q_.empty()) break;  // stopping, nothing left
        m = std::move(q_.front());
        q_.pop_front();
        in_flight_ = true;
      }
      space_.notify_all();
      const bool ok = detail::write_all(fd, m.data(), m.size());
      if (!ok) {
        ::close(fd);
        fd = -1;
      }
      detail::Lock lk(mu_);
      in_flight_ = false;
      if (ok) {
        ++stats_.sent;
      } else {
        ++stats_.dropped;
        stats_.connected = false;
      }
      recycle(std::move(m));
      space_.notify_all();
    }
    if (fd >= 0) ::close(fd);
  }

  Options o_;
  detail::Endpoint ep_;
  bool valid_ = false, started_ = false;
  pthread_t thread_{};
  detail::Mutex mu_;
  detail::Cond work_, space_;
  std::deque<std::vector<uint8_t>> q_;
  std::vector<std::vector<uint8_t>> pool_;
  Stats stats_;
  bool stop_ = false, in_flight_ = false;
};

// What `live` sends for every tracked set.
struct Pose {
  int64_t t_ns = 0;
  uint64_t seq = 0;
  uint32_t status = 0;         // 1 = tracking
  uint32_t skipped = 0;        // sets that arrived and were not tracked since the last pose
  double world_from_rig[7]{};  // tx ty tz qx qy qz qw, the rig being the IMU frame
  double velocity[3]{};
  double accel_bias[3]{};
  double gyro_bias[3]{};
  uint32_t num_obs = 0;
  uint32_t num_landmarks = 0;
  float track_ms = 0;
  float age_ms = 0;            // from the arrival of the set's last frame to this pose
};

class Subscriber {
 public:
  explicit Subscriber(std::string endpoint = kDefaultEndpoint, std::string name = "subscriber")
      : name_(std::move(name)) {
    valid_ = detail::parse_endpoint(endpoint, &ep_);
  }
  ~Subscriber() { drop(); }
  Subscriber(const Subscriber&) = delete;
  Subscriber& operator=(const Subscriber&) = delete;

  bool valid() const { return valid_; }
  bool connected() const { return fd_ >= 0; }

  // The next pose, connecting first when there is no connection. False when timeout_ms
  // passed without one (-1 = wait), or `live` is not there (call again: it reconnects).
  bool next(Pose* out, int timeout_ms) {
    if (!valid_) return false;
    if (fd_ < 0) {
      fd_ = detail::connect_endpoint(ep_, timeout_ms < 0 ? 1000 : timeout_ms);
      if (fd_ >= 0 && !detail::send_hello(fd_, "subscriber", name_, "none")) drop();
      if (fd_ < 0) return false;
    }
    for (;;) {
      // no pose yet is not a failure: `live` may be waiting for the rig to stand still
      pollfd pf{fd_, POLLIN, 0};
      const int rc = ::poll(&pf, 1, timeout_ms);
      if (rc == 0 || (rc < 0 && errno == EINTR)) return false;
      if (rc < 0) return fail();
      uint8_t h[kHeaderLen];
      if (!detail::read_all(fd_, h, kHeaderLen, kMessageTimeoutMs)) return fail();
      if (std::memcmp(h, "SRLK", 4) != 0 || detail::get16(h + 4) != kVersion) return fail();
      const uint16_t kind = detail::get16(h + 6);
      const uint32_t len = detail::get32(h + 8);
      if (kind != kPose || len != kPosePayload) {
        if (len > (64u << 20)) return fail();
        std::vector<uint8_t> skip(len);
        if (len > 0 && !detail::read_all(fd_, skip.data(), len, kMessageTimeoutMs))
          return fail();
        continue;
      }
      uint8_t p[kPosePayload];
      if (!detail::read_all(fd_, p, kPosePayload, kMessageTimeoutMs)) return fail();
      out->t_ns = static_cast<int64_t>(detail::get64(h + 16));
      out->seq = detail::get64(h + 24);
      out->status = detail::get32(p);
      out->skipped = detail::get32(p + 4);
      for (int k = 0; k < 7; ++k) out->world_from_rig[k] = detail::getf64(p + 8 + 8 * k);
      for (int k = 0; k < 3; ++k) {
        out->velocity[k] = detail::getf64(p + 64 + 8 * k);
        out->accel_bias[k] = detail::getf64(p + 88 + 8 * k);
        out->gyro_bias[k] = detail::getf64(p + 112 + 8 * k);
      }
      out->num_obs = detail::get32(p + 136);
      out->num_landmarks = detail::get32(p + 140);
      out->track_ms = detail::getf32(p + 144);
      out->age_ms = detail::getf32(p + 148);
      return true;
    }
  }

 private:
  // Once a message has started, the rest of it is expected this soon.
  static constexpr int kMessageTimeoutMs = 2000;
  // A message cut short would leave the stream out of step: start again.
  bool fail() {
    drop();
    return false;
  }
  void drop() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
  }

  detail::Endpoint ep_;
  std::string name_;
  bool valid_ = false;
  int fd_ = -1;
};

}  // namespace slamrs_link
