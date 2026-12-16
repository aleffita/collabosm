// Optional single-stream Basalt-Ada CLI intervention. Not for the HTTP service.
// Only an inherited, connected AF_UNIX socketpair, created by run_oz_bridge.py.
// A failed exchange fails the run; a declined exchange retains the standard path.
#pragma once
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <mutex>
#include <stdexcept>

namespace oz {
inline int channel() {
    const char* env=std::getenv("OZ_H32_FD");
    if (!env || !*env) return -1;
    char* end=nullptr;
    long fd=std::strtol(env,&end,10);
    sockaddr_storage peer{};
    socklen_t n=sizeof peer;
    timeval timeout{45,0};
    if (*end || fd<3 || fd>0x7fffffff || getpeername((int)fd,(sockaddr*)&peer,&n)
        || peer.ss_family!=AF_UNIX || n!=sizeof(sa_family_t)
        || setsockopt((int)fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof timeout)
        || setsockopt((int)fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof timeout))
        throw std::runtime_error("invalid OZ socketpair");
    return (int)fd;
}
inline void send_all(int fd,const void* data,size_t n) {
    auto p=(const char*)data;
    while(n) {
        auto r=send(fd,p,n,MSG_NOSIGNAL);
        if (r<0 && errno==EINTR) continue;
        if (r<=0) throw std::runtime_error("OZ send");
        p+=r; n-=r;
    }
}
inline void receive(int fd,void* data,size_t n) {
    auto p=(char*)data;
    while(n) {
        auto r=recv(fd,p,n,0);
        if (r<0 && errno==EINTR) continue;
        if (r<=0) throw std::runtime_error("OZ receive");
        p+=r; n-=r;
    }
}
// Zero means observe the reference after the pool. One means attempt direct dispatch.
inline bool enabled(int layer,bool before) {
    static const int fd=channel();
    static const bool direct=std::getenv("OZ_H32_DIRECT")!=nullptr;
    return fd>=0 && before==direct && layer==39;
}
inline bool row(int layer,int expert,int slot,int k,const float* x,float* out,bool before) {
    static const int fd=channel();
    static std::mutex lock;
    static int32_t serial=0;
    std::lock_guard<std::mutex> guard(lock);
    int32_t hdr[7]={0x4f5a33,++serial,layer,expert,slot,k,before?1:0};
    send_all(fd,hdr,sizeof hdr);
    send_all(fd,x,8192);
    if (!before) send_all(fd,out,8192);
    int32_t ack[2];
    receive(fd,ack,sizeof ack);
    if (ack[0]!=serial || (ack[1]!=0 && ack[1]!=1)) throw std::runtime_error("OZ generation");
    if (!ack[1]) return false;
    uint32_t result[2048];
    receive(fd,result,sizeof result);
    for(auto v:result) if ((v&0x7f800000u)==0x7f800000u) throw std::runtime_error("OZ nonfinite");
    std::memcpy(out,result,sizeof result);
    return true;
}
} // namespace oz
