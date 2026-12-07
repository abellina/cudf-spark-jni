/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cudf_jni_apis.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <string>

namespace {

constexpr char const* IO_EXCEPTION_CLASS = "java/io/IOException";

/** The Java string as a std::string. Returns false (with a Java exception pending) on failure. */
bool to_string(JNIEnv* env, jstring j_str, std::string& out)
{
  char const* chars = env->GetStringUTFChars(j_str, nullptr);
  if (chars == nullptr) { return false; }
  out = chars;
  env->ReleaseStringUTFChars(j_str, chars);
  return true;
}

/** Fills {@code addr} for {@code path}. Returns false if the path does not fit in sun_path. */
bool to_sockaddr(std::string const& path, sockaddr_un& addr)
{
  addr            = sockaddr_un{};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof(addr.sun_path)) { return false; }
  std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
  return true;
}

void throw_io(JNIEnv* env, std::string const& what, int err)
{
  std::string msg =
    what + " failed: " + std::strerror(err) + " (errno=" + std::to_string(err) + ")";
  cudf::jni::throw_java_exception(env, IO_EXCEPTION_CLASS, msg.c_str());
}

}  // namespace

extern "C" {

// ---- File descriptor passing: AF_UNIX SOCK_DGRAM, sendmsg/recvmsg with SCM_RIGHTS ----

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_bindFdReceiver(JNIEnv* env,
                                                                                   jclass,
                                                                                   jstring j_path)
{
  JNI_NULL_CHECK(env, j_path, "path is null", -1);
  JNI_TRY
  {
    std::string path;
    if (!to_string(env, j_path, path)) { return -1; }
    sockaddr_un addr;
    if (!to_sockaddr(path, addr)) {
      cudf::jni::throw_java_exception(
        env, "java/lang/IllegalArgumentException", ("socket path too long: " + path).c_str());
      return -1;
    }
    int sock = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (sock < 0) {
      throw_io(env, "socket(AF_UNIX, SOCK_DGRAM)", errno);
      return -1;
    }
    ::unlink(path.c_str());
    if (::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
      int err = errno;
      ::close(sock);
      throw_io(env, "bind(" + path + ")", err);
      return -1;
    }
    return static_cast<jint>(sock);
  }
  JNI_CATCH(env, -1);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_receiveFdAndClose(
  JNIEnv* env, jclass, jint j_receiver_fd, jstring j_path)
{
  JNI_NULL_CHECK(env, j_path, "path is null", -1);
  JNI_TRY
  {
    int const receiver_fd = static_cast<int>(j_receiver_fd);
    std::string path;
    bool const have_path = to_string(env, j_path, path);

    char dummy = 0;
    iovec iov{&dummy, sizeof(dummy)};
    alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int))];
    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = ctrl;
    msg.msg_controllen = sizeof(ctrl);

    ssize_t n;
    do {
      n = ::recvmsg(receiver_fd, &msg, MSG_CMSG_CLOEXEC);
    } while (n < 0 && errno == EINTR);
    int const err = errno;

    // The socket and its path are released whatever the outcome.
    ::close(receiver_fd);
    if (have_path) { ::unlink(path.c_str()); }
    if (!have_path) { return -1; }

    if (n < 0) {
      throw_io(env, "recvmsg(" + path + ")", err);
      return -1;
    }
    int fd = -1;
    for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
      if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS &&
          c->cmsg_len == CMSG_LEN(sizeof(int))) {
        std::memcpy(&fd, CMSG_DATA(c), sizeof(fd));
        break;
      }
    }
    if ((msg.msg_flags & MSG_CTRUNC) != 0) {
      if (fd >= 0) { ::close(fd); }
      cudf::jni::throw_java_exception(
        env, IO_EXCEPTION_CLASS, ("recvmsg(" + path + ") control data truncated").c_str());
      return -1;
    }
    if (fd < 0) {
      cudf::jni::throw_java_exception(
        env, IO_EXCEPTION_CLASS, ("recvmsg(" + path + ") carried no SCM_RIGHTS fd").c_str());
      return -1;
    }
    return static_cast<jint>(fd);
  }
  JNI_CATCH(env, -1);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_sendFdAndClose(JNIEnv* env,
                                                                                   jclass,
                                                                                   jstring j_path,
                                                                                   jint j_fd)
{
  JNI_NULL_CHECK(env, j_path, "path is null", );
  JNI_TRY
  {
    std::string path;
    if (!to_string(env, j_path, path)) { return; }
    sockaddr_un dest;
    if (!to_sockaddr(path, dest)) {
      cudf::jni::throw_java_exception(
        env, "java/lang/IllegalArgumentException", ("socket path too long: " + path).c_str());
      return;
    }
    int sock = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (sock < 0) {
      throw_io(env, "socket(AF_UNIX, SOCK_DGRAM)", errno);
      return;
    }

    char dummy = 0;
    iovec iov{&dummy, sizeof(dummy)};
    alignas(cmsghdr) char ctrl[CMSG_SPACE(sizeof(int))];
    std::memset(ctrl, 0, sizeof(ctrl));
    msghdr msg{};
    msg.msg_name       = &dest;
    msg.msg_namelen    = sizeof(dest);
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = ctrl;
    msg.msg_controllen = sizeof(ctrl);
    cmsghdr* c         = CMSG_FIRSTHDR(&msg);
    c->cmsg_level      = SOL_SOCKET;
    c->cmsg_type       = SCM_RIGHTS;
    c->cmsg_len        = CMSG_LEN(sizeof(int));
    int const fd       = static_cast<int>(j_fd);
    std::memcpy(CMSG_DATA(c), &fd, sizeof(fd));

    ssize_t n;
    do {
      n = ::sendmsg(sock, &msg, 0);
    } while (n < 0 && errno == EINTR);
    int const err = errno;
    ::close(sock);
    if (n < 0) {
      throw_io(env, "sendmsg(" + path + ")", err);
      return;
    }

    // The receiver now holds its own copy of the open file description.
    ::close(fd);
  }
  JNI_CATCH(env, );
}

// ---- Attributes ----

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_getMemPoolAttribute(
  JNIEnv* env, jclass, jlong j_pool, jint j_attr)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cuuint64_t value = 0;
    CUDF_CUDA_TRY(cudaMemPoolGetAttribute(
      reinterpret_cast<cudaMemPool_t>(j_pool), static_cast<cudaMemPoolAttr>(j_attr), &value));
    return static_cast<jlong>(value);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_IpcMemUtils_pointerAttributes(JNIEnv* env, jclass, jlong j_ptr)
{
  JNI_TRY
  {
    cudaPointerAttributes attr{};
    cudaError_t rc = cudaPointerGetAttributes(&attr, reinterpret_cast<void const*>(j_ptr));
    if (rc != cudaSuccess) { cudaGetLastError(); }
    jlong vals[3] = {
      static_cast<jlong>(rc), static_cast<jlong>(attr.type), static_cast<jlong>(attr.device)};
    jlongArray out = env->NewLongArray(3);
    if (out == nullptr) { return nullptr; }
    env->SetLongArrayRegion(out, 0, 3, vals);
    return out;
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"
