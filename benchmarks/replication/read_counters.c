#include <stdint.h>
#include <libproc.h>
#include <unistd.h>
int sample_reads(uint64_t *disk_read, uint64_t *peak) {
  struct rusage_info_v4 info = {0};
  int rc = proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&info);
  if (rc) return rc;
  *disk_read = info.ri_diskio_bytesread;
  *peak = info.ri_lifetime_max_phys_footprint;
  return 0;
}
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
int residency(const char* path, uint64_t *resident, uint64_t *pages) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) || st.st_size <= 0) { close(fd); return -2; }
  size_t len = st.st_size, ps = getpagesize();
  *pages = (len + ps - 1)/ps; *resident = 0;
  char *vec = calloc(*pages, 1);
  if (!vec) { close(fd); return -3; }
  void *map = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);
  if (map == MAP_FAILED) { free(vec); close(fd); return -4; }
  int rc = mincore(map, len, vec);
  if (!rc) for (size_t i=0;i<*pages;i++) if (vec[i] & MINCORE_INCORE) (*resident)++;
  munmap(map,len); free(vec); close(fd);
  return rc;
}
