// Additional trial only. One contiguous file read per expert into a worker-local
// scratch buffer. CPU copies into the nine MLX views. Same full records as preadv.
#include <unistd.h>
#include <sys/uio.h>
#include <string.h>
#include <errno.h>
#include <stdlib.h>
#include <pthread.h>

static pthread_key_t staging_key;
static pthread_once_t staging_once = PTHREAD_ONCE_INIT;
static int staging_error;
static void staging_init(void) { staging_error=pthread_key_create(&staging_key,free); }

static ssize_t staged_read(int fd, const struct iovec *vec, int n, off_t offset) {
    pthread_once(&staging_once,staging_init);
    if (staging_error) {errno=staging_error;return -1;}
    enum { CAP=1769472 };
    char *mem=pthread_getspecific(staging_key);
    if (!mem) {
        void *new_buf=NULL;
        if(posix_memalign(&new_buf,16384,CAP) || pthread_setspecific(staging_key,new_buf)) {
            free(new_buf);errno=ENOMEM;return -1;
        }
        mem=new_buf;
    }
    size_t bytes=0;
    for(int i=0;i<n;i++) {
        if (vec[i].iov_len>CAP-bytes) {errno=EINVAL;return -1;}
        bytes+=vec[i].iov_len;
    }
    ssize_t got=pread(fd,mem,bytes,offset);
    if(got==(ssize_t)bytes) {
        for(int i=0;i<n;i++) {
            memcpy(vec[i].iov_base,mem,vec[i].iov_len);
            mem+=vec[i].iov_len;
        }
    }
    return got;
}
#define preadv staged_read
