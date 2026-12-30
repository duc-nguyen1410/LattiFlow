/* Mutation test for the halo check (docs/mpi-guide.md §7.2): break one
 * direction of the halo exchange without touching LattiFlow.
 *
 * LattiFlow sends its ghost planes with two MPI_Sendrecv calls per field and
 * step (include/lattiflow/detail/uniform/halo.hpp): tag 0 carries plane nl up to the
 * next rank's ghost plane 0, tag 1 carries plane 1 down to the previous rank's
 * ghost plane nl + 1. This library, loaded with LD_PRELOAD, wraps MPI_Sendrecv
 * through the standard PMPI profiling interface:
 *
 *   LATTIFLOW_DROP_HALO=up|down   the message of tag 0 (up) or 1 (down) is
 *                                 lost: the ghost plane receives zeros;
 *   LATTIFLOW_LATE_HALO=up|down   that message arrives one exchange late: the
 *                                 ghost plane gets the previous message of the
 *                                 same field (a subtle, "almost right" bug).
 *
 * The sends always happen, so nothing deadlocks.
 *
 *   mpicc -shared -fPIC -O2 docs/mpi/drop_halo.c -o build/mpi/libdrop_halo.so
 *   mpirun -n 2 -x LD_PRELOAD=$PWD/build/mpi/libdrop_halo.so -x LATTIFLOW_DROP_HALO=up \
 *          build/mpi/mpi_checks halo --device cpu
 *
 * CPU only (on a GPU with a CUDA-aware MPI the buffer is device memory).
 */
#include <mpi.h>
#include <stdlib.h>
#include <string.h>

static int mode = -2;   /* -2: not read yet, -1: off, 0: drop, 1: late */
static int which = -1;  /* the tag that is broken */

/* "late": the last message per (communicator, size): per solver and field.
 * Every LattiFlow solver duplicates its communicator, so solvers do not mix. */
#define SLOTS 32
static struct { MPI_Comm comm; int count; void* data; } last[SLOTS];

static int parse(const char* e) { return !e ? -1 : !strcmp(e, "up") ? 0 : !strcmp(e, "down") ? 1 : -1; }

int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag,
                 void* recvbuf, int recvcount, MPI_Datatype recvtype, int source, int recvtag,
                 MPI_Comm comm, MPI_Status* status) {
  if (mode == -2) {
    const int d = parse(getenv("LATTIFLOW_DROP_HALO")), l = parse(getenv("LATTIFLOW_LATE_HALO"));
    mode = d >= 0 ? 0 : l >= 0 ? 1 : -1;
    which = d >= 0 ? d : l;
  }
  const int rc = PMPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag, recvbuf, recvcount,
                               recvtype, source, recvtag, comm, status);
  if (mode < 0 || recvtag != which) return rc;
  int size = 0;
  MPI_Type_size(recvtype, &size);
  const size_t bytes = (size_t)size * (size_t)recvcount;
  if (mode == 0) {
    memset(recvbuf, 0, bytes); /* lost */
    return rc;
  }
  for (int k = 0; k < SLOTS; ++k) { /* late: swap in the previous message */
    if (last[k].data == NULL) {
      last[k].comm = comm;
      last[k].count = recvcount;
      last[k].data = malloc(bytes);
      memcpy(last[k].data, recvbuf, bytes); /* first time: nothing older to give */
      return rc;
    }
    if (last[k].comm == comm && last[k].count == recvcount) {
      void* now = malloc(bytes);
      memcpy(now, recvbuf, bytes);
      memcpy(recvbuf, last[k].data, bytes);
      free(last[k].data);
      last[k].data = now;
      return rc;
    }
  }
  return rc;
}

/* A freed communicator handle may be reused by the next solver: forget its
 * messages. */
int MPI_Comm_free(MPI_Comm* comm) {
  for (int k = 0; k < SLOTS; ++k)
    if (last[k].data != NULL && last[k].comm == *comm) {
      free(last[k].data);
      last[k].data = NULL;
      last[k].comm = MPI_COMM_NULL;
    }
  return PMPI_Comm_free(comm);
}
