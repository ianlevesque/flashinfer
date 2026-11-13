// In-process stand-in for <infiniband/verbs.h>.
//
// Lets tests compile flashinfer/experimental/b12x/comm/roce/_roce_proxy.c unchanged
// and run it without RDMA hardware or libibverbs: put this directory first on the
// include path and do not link libibverbs.  Every "device" lives in the calling
// process, so a peer's region address is a valid local pointer and an RDMA write is a
// memcpy, executed by ibv_post_send in work-request order.
//
// What a NIC would enforce is checked here, and a violation completes the work request
// with an error status exactly once (the queue pair then refuses further posts):
//   - the queue pair is in RTS and its peer queue pair is connected back to it, on the
//     device whose GID the address vector named;
//   - the rkey names a region registered with remote-write access in the protection
//     domain of that peer queue pair, and the write lies inside it;
//   - a non-inline source lies inside a region of the local protection domain;
//   - an inline payload fits max_inline_data;
//   - the send queue never holds more than max_send_wr work requests (an unsignaled
//     request stays queued until a later signaled one on the same queue pair is polled).
// Every executed write is appended to a log that tests read back through the
// fake_verbs_* functions at the end of this file.
//
// Only what _roce_proxy.c uses is declared.  One translation unit may include this file.

#ifndef B12X_TESTS_FAKE_INFINIBAND_VERBS_H_
#define B12X_TESTS_FAKE_INFINIBAND_VERBS_H_

#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum ibv_port_state { IBV_PORT_DOWN = 1, IBV_PORT_ACTIVE = 4 };
enum ibv_mtu { IBV_MTU_1024 = 3, IBV_MTU_4096 = 5 };
enum ibv_qp_type { IBV_QPT_RC = 2 };
enum ibv_qp_state { IBV_QPS_RESET, IBV_QPS_INIT, IBV_QPS_RTR, IBV_QPS_RTS, IBV_QPS_ERR = 6 };
enum ibv_access_flags { IBV_ACCESS_LOCAL_WRITE = 1, IBV_ACCESS_REMOTE_WRITE = 2 };
enum ibv_wr_opcode { IBV_WR_RDMA_WRITE = 0 };
enum ibv_send_flags { IBV_SEND_SIGNALED = 1 << 1, IBV_SEND_INLINE = 1 << 3 };
enum ibv_wc_status {
  IBV_WC_SUCCESS = 0,
  IBV_WC_LOC_PROT_ERR = 4,
  IBV_WC_WR_FLUSH_ERR = 5,
  IBV_WC_REM_ACCESS_ERR = 10,
};
enum ibv_qp_attr_mask {
  IBV_QP_STATE = 1 << 0,
  IBV_QP_ACCESS_FLAGS = 1 << 3,
  IBV_QP_PKEY_INDEX = 1 << 4,
  IBV_QP_PORT = 1 << 5,
  IBV_QP_AV = 1 << 7,
  IBV_QP_PATH_MTU = 1 << 8,
  IBV_QP_TIMEOUT = 1 << 9,
  IBV_QP_RETRY_CNT = 1 << 10,
  IBV_QP_RNR_RETRY = 1 << 11,
  IBV_QP_RQ_PSN = 1 << 12,
  IBV_QP_MAX_QP_RD_ATOMIC = 1 << 13,
  IBV_QP_MIN_RNR_TIMER = 1 << 15,
  IBV_QP_SQ_PSN = 1 << 16,
  IBV_QP_MAX_DEST_RD_ATOMIC = 1 << 17,
  IBV_QP_DEST_QPN = 1 << 20,
};

union ibv_gid {
  uint8_t raw[16];
};

struct ibv_device {
  char name[16];
  int index;
};

struct ibv_context {
  struct ibv_device* device;
};

struct ibv_pd {
  struct ibv_context* context;
};

struct ibv_mr {
  struct ibv_pd* pd;
  void* addr;
  size_t length;
  uint32_t lkey;
  uint32_t rkey;
  int access;
};

struct ibv_wc {
  uint64_t wr_id;
  enum ibv_wc_status status;
  uint32_t vendor_err;
  // Send-queue entries this completion releases (stand-in bookkeeping).
  struct ibv_qp* fake_qp;
  uint32_t fake_released;
};

struct ibv_cq {
  struct ibv_context* context;
  struct ibv_wc* ring;
  uint32_t capacity;
  uint32_t head;
  uint32_t count;
  int overflowed;
};

struct ibv_qp_cap {
  uint32_t max_send_wr;
  uint32_t max_recv_wr;
  uint32_t max_send_sge;
  uint32_t max_recv_sge;
  uint32_t max_inline_data;
};

struct ibv_qp_init_attr {
  void* qp_context;
  struct ibv_cq* send_cq;
  struct ibv_cq* recv_cq;
  void* srq;
  struct ibv_qp_cap cap;
  enum ibv_qp_type qp_type;
  int sq_sig_all;
};

struct ibv_global_route {
  union ibv_gid dgid;
  uint32_t flow_label;
  uint8_t sgid_index;
  uint8_t hop_limit;
  uint8_t traffic_class;
};

struct ibv_ah_attr {
  struct ibv_global_route grh;
  uint16_t dlid;
  uint8_t sl;
  uint8_t src_path_bits;
  uint8_t static_rate;
  uint8_t is_global;
  uint8_t port_num;
};

struct ibv_qp_attr {
  enum ibv_qp_state qp_state;
  enum ibv_mtu path_mtu;
  uint32_t rq_psn;
  uint32_t sq_psn;
  uint32_t dest_qp_num;
  int qp_access_flags;
  struct ibv_ah_attr ah_attr;
  uint16_t pkey_index;
  uint8_t max_rd_atomic;
  uint8_t max_dest_rd_atomic;
  uint8_t min_rnr_timer;
  uint8_t port_num;
  uint8_t timeout;
  uint8_t retry_cnt;
  uint8_t rnr_retry;
};

struct ibv_qp {
  struct ibv_pd* pd;
  struct ibv_cq* send_cq;
  uint32_t qp_num;
  enum ibv_qp_state state;
  struct ibv_qp_cap cap;
  uint32_t dest_qp_num;
  union ibv_gid dgid;
  uint8_t traffic_class;
  uint32_t queued;
  uint32_t unsignaled;
};

struct ibv_port_attr {
  enum ibv_port_state state;
  enum ibv_mtu active_mtu;
  uint16_t lid;
};

struct ibv_sge {
  uint64_t addr;
  uint32_t length;
  uint32_t lkey;
};

struct ibv_send_wr {
  uint64_t wr_id;
  struct ibv_send_wr* next;
  struct ibv_sge* sg_list;
  int num_sge;
  enum ibv_wr_opcode opcode;
  unsigned int send_flags;
  union {
    struct {
      uint64_t remote_addr;
      uint32_t rkey;
    } rdma;
  } wr;
};

#define FAKE_VERBS_DEVICES 4
#define FAKE_VERBS_MAX_MRS 1024
#define FAKE_VERBS_MAX_QPS 16384
#define FAKE_VERBS_LOG_CAPACITY (1u << 16)
#define FAKE_VERBS_EXPORT __attribute__((visibility("default")))

// One executed RDMA write.
typedef struct {
  uint64_t remote_addr;
  uint64_t wr_id;
  uint32_t length;
  uint32_t device;         // local device index the write was posted on
  uint32_t remote_device;  // device index of the peer queue pair
  uint32_t flags;          // ibv_send_flags of the work request
  uint32_t traffic_class;
  uint32_t qp_num;
} fake_verbs_write_t;

static struct ibv_device fake_verbs_devices[FAKE_VERBS_DEVICES] = {
    {"fake0", 0}, {"fake1", 1}, {"fake2", 2}, {"fake3", 3}};
static struct ibv_device* fake_verbs_device_list[FAKE_VERBS_DEVICES + 1] = {
    &fake_verbs_devices[0], &fake_verbs_devices[1], &fake_verbs_devices[2], &fake_verbs_devices[3],
    NULL};
static pthread_mutex_t fake_verbs_lock = PTHREAD_MUTEX_INITIALIZER;
static struct ibv_mr* fake_verbs_mrs[FAKE_VERBS_MAX_MRS];
static struct ibv_qp* fake_verbs_qps[FAKE_VERBS_MAX_QPS];
static uint32_t fake_verbs_next_key = 0x1000;
static fake_verbs_write_t fake_verbs_log[FAKE_VERBS_LOG_CAPACITY];
static uint64_t fake_verbs_log_len;
static uint64_t fake_verbs_violations;
static uint32_t fake_verbs_queue_high;
static char fake_verbs_violation[256];

static inline struct ibv_device** ibv_get_device_list(int* num) {
  if (num != NULL) {
    *num = FAKE_VERBS_DEVICES;
  }
  return fake_verbs_device_list;
}

static inline void ibv_free_device_list(struct ibv_device** list) { (void)list; }

static inline const char* ibv_get_device_name(struct ibv_device* device) { return device->name; }

static inline struct ibv_context* ibv_open_device(struct ibv_device* device) {
  struct ibv_context* context = calloc(1, sizeof(*context));
  if (context != NULL) {
    context->device = device;
  }
  return context;
}

static inline int ibv_close_device(struct ibv_context* context) {
  free(context);
  return 0;
}

static inline int ibv_query_port(struct ibv_context* context, uint8_t port,
                                 struct ibv_port_attr* attr) {
  (void)context;
  if (port != 1) {
    return EINVAL;
  }
  attr->state = IBV_PORT_ACTIVE;
  attr->active_mtu = IBV_MTU_4096;
  attr->lid = 0;
  return 0;
}

static inline void fake_verbs_device_gid(const struct ibv_device* device, union ibv_gid* gid) {
  memset(gid, 0, sizeof(*gid));
  gid->raw[10] = 0xff;
  gid->raw[11] = 0xff;
  gid->raw[12] = 10;
  gid->raw[14] = (uint8_t)device->index;
  gid->raw[15] = 1;
}

static inline int ibv_query_gid(struct ibv_context* context, uint8_t port, int index,
                                union ibv_gid* gid) {
  (void)index;
  if (port != 1) {
    return -1;
  }
  fake_verbs_device_gid(context->device, gid);
  return 0;
}

static inline struct ibv_pd* ibv_alloc_pd(struct ibv_context* context) {
  struct ibv_pd* pd = calloc(1, sizeof(*pd));
  if (pd != NULL) {
    pd->context = context;
  }
  return pd;
}

static inline int ibv_dealloc_pd(struct ibv_pd* pd) {
  free(pd);
  return 0;
}

static inline struct ibv_mr* ibv_reg_mr(struct ibv_pd* pd, void* addr, size_t length, int access) {
  struct ibv_mr* mr = calloc(1, sizeof(*mr));
  if (mr == NULL) {
    return NULL;
  }
  mr->pd = pd;
  mr->addr = addr;
  mr->length = length;
  mr->access = access;
  pthread_mutex_lock(&fake_verbs_lock);
  int slot = -1;
  for (int i = 0; i < FAKE_VERBS_MAX_MRS; i++) {
    if (fake_verbs_mrs[i] == NULL) {
      slot = i;
      break;
    }
  }
  if (slot >= 0) {
    // Keys are never reused, so a stale key cannot name a newer region.
    mr->lkey = fake_verbs_next_key++;
    mr->rkey = fake_verbs_next_key++;
    fake_verbs_mrs[slot] = mr;
  }
  pthread_mutex_unlock(&fake_verbs_lock);
  if (slot < 0) {
    free(mr);
    errno = ENOMEM;
    return NULL;
  }
  return mr;
}

static inline int ibv_dereg_mr(struct ibv_mr* mr) {
  pthread_mutex_lock(&fake_verbs_lock);
  for (int i = 0; i < FAKE_VERBS_MAX_MRS; i++) {
    if (fake_verbs_mrs[i] == mr) {
      fake_verbs_mrs[i] = NULL;
    }
  }
  pthread_mutex_unlock(&fake_verbs_lock);
  free(mr);
  return 0;
}

static inline struct ibv_cq* ibv_create_cq(struct ibv_context* context, int cqe, void* cq_context,
                                           void* channel, int comp_vector) {
  (void)cq_context;
  (void)channel;
  (void)comp_vector;
  struct ibv_cq* cq = calloc(1, sizeof(*cq));
  if (cq == NULL) {
    return NULL;
  }
  cq->context = context;
  cq->capacity = (uint32_t)cqe;
  cq->ring = calloc((size_t)cqe, sizeof(*cq->ring));
  if (cq->ring == NULL) {
    free(cq);
    return NULL;
  }
  return cq;
}

static inline int ibv_destroy_cq(struct ibv_cq* cq) {
  free(cq->ring);
  free(cq);
  return 0;
}

static inline struct ibv_qp* ibv_create_qp(struct ibv_pd* pd, struct ibv_qp_init_attr* attr) {
  if (attr->qp_type != IBV_QPT_RC || attr->send_cq == NULL) {
    errno = EINVAL;
    return NULL;
  }
  struct ibv_qp* qp = calloc(1, sizeof(*qp));
  if (qp == NULL) {
    return NULL;
  }
  qp->pd = pd;
  qp->send_cq = attr->send_cq;
  qp->cap = attr->cap;
  qp->state = IBV_QPS_RESET;
  pthread_mutex_lock(&fake_verbs_lock);
  // Queue pair number 0 is what the proxy publishes for "no queue pair".
  for (uint32_t i = 1; i < FAKE_VERBS_MAX_QPS; i++) {
    if (fake_verbs_qps[i] == NULL) {
      fake_verbs_qps[i] = qp;
      qp->qp_num = i;
      break;
    }
  }
  pthread_mutex_unlock(&fake_verbs_lock);
  if (qp->qp_num == 0) {
    free(qp);
    errno = ENOMEM;
    return NULL;
  }
  return qp;
}

static inline int ibv_destroy_qp(struct ibv_qp* qp) {
  pthread_mutex_lock(&fake_verbs_lock);
  fake_verbs_qps[qp->qp_num] = NULL;
  pthread_mutex_unlock(&fake_verbs_lock);
  free(qp);
  return 0;
}

static inline int ibv_modify_qp(struct ibv_qp* qp, struct ibv_qp_attr* attr, int mask) {
  if (!(mask & IBV_QP_STATE)) {
    return EINVAL;
  }
  pthread_mutex_lock(&fake_verbs_lock);
  int rc = 0;
  switch (attr->qp_state) {
    case IBV_QPS_INIT:
      if (qp->state != IBV_QPS_RESET || !(mask & IBV_QP_PORT) || attr->port_num != 1) {
        rc = EINVAL;
      }
      break;
    case IBV_QPS_RTR:
      if (qp->state != IBV_QPS_INIT || !(mask & IBV_QP_AV) || !(mask & IBV_QP_DEST_QPN) ||
          !attr->ah_attr.is_global || attr->ah_attr.port_num != 1) {
        rc = EINVAL;
      } else {
        qp->dest_qp_num = attr->dest_qp_num;
        qp->dgid = attr->ah_attr.grh.dgid;
        qp->traffic_class = attr->ah_attr.grh.traffic_class;
      }
      break;
    case IBV_QPS_RTS:
      if (qp->state != IBV_QPS_RTR) {
        rc = EINVAL;
      }
      break;
    default:
      rc = EINVAL;
  }
  if (rc == 0) {
    qp->state = attr->qp_state;
  }
  pthread_mutex_unlock(&fake_verbs_lock);
  return rc;
}

// Caller holds fake_verbs_lock.
static inline const struct ibv_mr* fake_verbs_find_mr(uint32_t key, int remote) {
  for (int i = 0; i < FAKE_VERBS_MAX_MRS; i++) {
    const struct ibv_mr* mr = fake_verbs_mrs[i];
    if (mr != NULL && (remote ? mr->rkey : mr->lkey) == key) {
      return mr;
    }
  }
  return NULL;
}

static inline int fake_verbs_inside(const struct ibv_mr* mr, uint64_t addr, uint64_t length) {
  uint64_t base = (uint64_t)(uintptr_t)mr->addr;
  return addr >= base && length <= mr->length && addr - base <= mr->length - length;
}

// Caller holds fake_verbs_lock.
static inline void fake_verbs_complete(struct ibv_qp* qp, uint64_t wr_id, enum ibv_wc_status status,
                                       uint32_t released) {
  struct ibv_cq* cq = qp->send_cq;
  if (cq->count == cq->capacity) {
    cq->overflowed = 1;
    return;
  }
  struct ibv_wc* wc = &cq->ring[(cq->head + cq->count) % cq->capacity];
  memset(wc, 0, sizeof(*wc));
  wc->wr_id = wr_id;
  wc->status = status;
  wc->vendor_err = status == IBV_WC_SUCCESS ? 0 : 0xfa4e;
  wc->fake_qp = qp;
  wc->fake_released = released;
  cq->count += 1;
}

// Caller holds fake_verbs_lock.  Returns the completion status of one work request and
// executes it when it is valid.
static inline enum ibv_wc_status fake_verbs_execute(struct ibv_qp* qp,
                                                    const struct ibv_send_wr* wr) {
#define FAKE_VERBS_FAIL(status, ...)                                           \
  do {                                                                         \
    snprintf(fake_verbs_violation, sizeof(fake_verbs_violation), __VA_ARGS__); \
    fake_verbs_violations += 1;                                                \
    return (status);                                                           \
  } while (0)
  if (wr->opcode != IBV_WR_RDMA_WRITE || wr->num_sge != 1) {
    FAKE_VERBS_FAIL(IBV_WC_LOC_PROT_ERR, "qp %u: unsupported work request", qp->qp_num);
  }
  const struct ibv_sge* sge = &wr->sg_list[0];
  struct ibv_qp* peer =
      qp->dest_qp_num < FAKE_VERBS_MAX_QPS ? fake_verbs_qps[qp->dest_qp_num] : NULL;
  if (peer == NULL || peer->state < IBV_QPS_RTR || peer->state == IBV_QPS_ERR ||
      peer->dest_qp_num != qp->qp_num) {
    FAKE_VERBS_FAIL(IBV_WC_REM_ACCESS_ERR, "qp %u: peer qp %u is not connected back", qp->qp_num,
                    qp->dest_qp_num);
  }
  union ibv_gid peer_gid;
  fake_verbs_device_gid(peer->pd->context->device, &peer_gid);
  if (memcmp(peer_gid.raw, qp->dgid.raw, 16) != 0) {
    FAKE_VERBS_FAIL(IBV_WC_REM_ACCESS_ERR, "qp %u: address vector names another device than %s",
                    qp->qp_num, peer->pd->context->device->name);
  }
  if (wr->send_flags & IBV_SEND_INLINE) {
    if (sge->length > qp->cap.max_inline_data) {
      FAKE_VERBS_FAIL(IBV_WC_LOC_PROT_ERR, "qp %u: inline payload of %u bytes", qp->qp_num,
                      sge->length);
    }
  } else {
    const struct ibv_mr* local = fake_verbs_find_mr(sge->lkey, 0);
    if (local == NULL || local->pd != qp->pd || !fake_verbs_inside(local, sge->addr, sge->length)) {
      FAKE_VERBS_FAIL(IBV_WC_LOC_PROT_ERR, "qp %u: source [%#llx, +%u) is outside lkey %#x",
                      qp->qp_num, (unsigned long long)sge->addr, sge->length, sge->lkey);
    }
  }
  const struct ibv_mr* remote = fake_verbs_find_mr(wr->wr.rdma.rkey, 1);
  if (remote == NULL || remote->pd != peer->pd || !(remote->access & IBV_ACCESS_REMOTE_WRITE) ||
      !fake_verbs_inside(remote, wr->wr.rdma.remote_addr, sge->length)) {
    FAKE_VERBS_FAIL(IBV_WC_REM_ACCESS_ERR,
                    "qp %u: write [%#llx, +%u) is outside rkey %#x of device %s", qp->qp_num,
                    (unsigned long long)wr->wr.rdma.remote_addr, sge->length, wr->wr.rdma.rkey,
                    peer->pd->context->device->name);
  }
#undef FAKE_VERBS_FAIL
  memcpy((void*)(uintptr_t)wr->wr.rdma.remote_addr, (const void*)(uintptr_t)sge->addr, sge->length);
  if (fake_verbs_log_len < FAKE_VERBS_LOG_CAPACITY) {
    fake_verbs_write_t* entry = &fake_verbs_log[fake_verbs_log_len];
    entry->remote_addr = wr->wr.rdma.remote_addr;
    entry->wr_id = wr->wr_id;
    entry->length = sge->length;
    entry->device = (uint32_t)qp->pd->context->device->index;
    entry->remote_device = (uint32_t)peer->pd->context->device->index;
    entry->flags = wr->send_flags;
    entry->traffic_class = qp->traffic_class;
    entry->qp_num = qp->qp_num;
  }
  fake_verbs_log_len += 1;
  return IBV_WC_SUCCESS;
}

static inline int ibv_post_send(struct ibv_qp* qp, struct ibv_send_wr* wr,
                                struct ibv_send_wr** bad_wr) {
  pthread_mutex_lock(&fake_verbs_lock);
  int rc = 0;
  for (struct ibv_send_wr* cur = wr; cur != NULL; cur = cur->next) {
    if (qp->state != IBV_QPS_RTS) {
      *bad_wr = cur;
      rc = EINVAL;
      break;
    }
    if (qp->queued >= qp->cap.max_send_wr) {
      snprintf(fake_verbs_violation, sizeof(fake_verbs_violation),
               "qp %u: send queue of %u work requests is full", qp->qp_num, qp->cap.max_send_wr);
      fake_verbs_violations += 1;
      *bad_wr = cur;
      rc = ENOMEM;
      break;
    }
    qp->queued += 1;
    if (qp->queued > fake_verbs_queue_high) {
      fake_verbs_queue_high = qp->queued;
    }
    enum ibv_wc_status status = fake_verbs_execute(qp, cur);
    if (status != IBV_WC_SUCCESS) {
      // A failed request always completes, signaled or not, and the queue pair stops.
      fake_verbs_complete(qp, cur->wr_id, status, qp->unsignaled + 1);
      qp->unsignaled = 0;
      qp->state = IBV_QPS_ERR;
      break;
    }
    if (cur->send_flags & IBV_SEND_SIGNALED) {
      fake_verbs_complete(qp, cur->wr_id, IBV_WC_SUCCESS, qp->unsignaled + 1);
      qp->unsignaled = 0;
    } else {
      qp->unsignaled += 1;
    }
  }
  pthread_mutex_unlock(&fake_verbs_lock);
  return rc;
}

static inline int ibv_poll_cq(struct ibv_cq* cq, int num_entries, struct ibv_wc* wc) {
  pthread_mutex_lock(&fake_verbs_lock);
  int n = 0;
  if (cq->overflowed) {
    n = -1;
    errno = EOVERFLOW;
  } else {
    while (n < num_entries && cq->count > 0) {
      wc[n] = cq->ring[cq->head];
      wc[n].fake_qp->queued -= wc[n].fake_released;
      cq->head = (cq->head + 1) % cq->capacity;
      cq->count -= 1;
      n += 1;
    }
  }
  pthread_mutex_unlock(&fake_verbs_lock);
  return n;
}

static inline const char* ibv_wc_status_str(enum ibv_wc_status status) {
  switch (status) {
    case IBV_WC_SUCCESS:
      return "success";
    case IBV_WC_LOC_PROT_ERR:
      return "local protection error";
    case IBV_WC_WR_FLUSH_ERR:
      return "work request flushed";
    case IBV_WC_REM_ACCESS_ERR:
      return "remote access error";
    default:
      return "unknown";
  }
}

// ---- test accessors ---------------------------------------------------------------

// Writes executed since the last reset (may exceed the retained log capacity).
FAKE_VERBS_EXPORT uint64_t fake_verbs_write_count(void) {
  pthread_mutex_lock(&fake_verbs_lock);
  uint64_t n = fake_verbs_log_len;
  pthread_mutex_unlock(&fake_verbs_lock);
  return n;
}

// out = {remote_addr, wr_id, length, device, remote_device, flags, traffic_class, qp_num}
FAKE_VERBS_EXPORT int fake_verbs_write(uint64_t index, uint64_t* out) {
  pthread_mutex_lock(&fake_verbs_lock);
  int rc = -1;
  if (index < fake_verbs_log_len && index < FAKE_VERBS_LOG_CAPACITY) {
    const fake_verbs_write_t* entry = &fake_verbs_log[index];
    out[0] = entry->remote_addr;
    out[1] = entry->wr_id;
    out[2] = entry->length;
    out[3] = entry->device;
    out[4] = entry->remote_device;
    out[5] = entry->flags;
    out[6] = entry->traffic_class;
    out[7] = entry->qp_num;
    rc = 0;
  }
  pthread_mutex_unlock(&fake_verbs_lock);
  return rc;
}

FAKE_VERBS_EXPORT void fake_verbs_reset_log(void) {
  pthread_mutex_lock(&fake_verbs_lock);
  fake_verbs_log_len = 0;
  fake_verbs_violations = 0;
  fake_verbs_violation[0] = '\0';
  fake_verbs_queue_high = 0;
  pthread_mutex_unlock(&fake_verbs_lock);
}

// Work requests refused since the last reset, and the text of the latest refusal.
FAKE_VERBS_EXPORT uint64_t fake_verbs_violation_count(void) {
  pthread_mutex_lock(&fake_verbs_lock);
  uint64_t n = fake_verbs_violations;
  pthread_mutex_unlock(&fake_verbs_lock);
  return n;
}

FAKE_VERBS_EXPORT const char* fake_verbs_last_violation(void) { return fake_verbs_violation; }

// Most work requests any one send queue held at once since the last reset.
FAKE_VERBS_EXPORT uint32_t fake_verbs_queue_high_water(void) {
  pthread_mutex_lock(&fake_verbs_lock);
  uint32_t most = fake_verbs_queue_high;
  pthread_mutex_unlock(&fake_verbs_lock);
  return most;
}

#endif  // B12X_TESTS_FAKE_INFINIBAND_VERBS_H_
