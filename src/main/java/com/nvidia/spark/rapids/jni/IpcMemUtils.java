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

package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.NativeDepsLoader;

/**
 * Utilities for sharing device memory between processes on the same host.
 *
 * <ul>
 *   <li>File descriptor passing over a Unix domain socket. A CUDA memory pool is shared this
 *       way: the exporting process gets a POSIX fd from {@code Cuda.memPoolExportToPosixFd}, and
 *       the importing process needs its own copy of that fd for
 *       {@code Cuda.memPoolImportFromPosixFd}. An fd number has no meaning in another process,
 *       so it is sent with {@code SCM_RIGHTS}, and the kernel installs a duplicate in the
 *       receiver. The receiver binds a socket with {@link #bindFdReceiver}, gives the sender the
 *       path by other means, and blocks in {@link #receiveFdAndClose}. The sender calls
 *       {@link #sendFdAndClose}.</li>
 *   <li>Memory pool and pointer attributes, for diagnostics.</li>
 * </ul>
 */
public final class IpcMemUtils {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private IpcMemUtils() {}

  // ---- File descriptor passing ----

  /**
   * Bind an {@code AF_UNIX} datagram socket at {@code path}. A file already at {@code path} is
   * removed first.
   *
   * @param path the socket path, shorter than {@code sun_path} (108 bytes on Linux)
   * @return the bound socket's fd, for {@link #receiveFdAndClose}
   * @throws java.io.IOException if the socket cannot be created or bound
   */
  public static native int bindFdReceiver(String path);

  /**
   * Block until one fd arrives on {@code receiverFd}. {@code receiverFd} is closed and
   * {@code path} removed whether or not an fd arrives.
   *
   * @param receiverFd the fd returned by {@link #bindFdReceiver}
   * @param path the path {@code receiverFd} is bound at
   * @return the received fd, which the caller owns
   * @throws java.io.IOException if the receive fails or the message carries no fd
   */
  public static native int receiveFdAndClose(int receiverFd, String path);

  /**
   * Send {@code fd} to the socket bound at {@code path}, then close {@code fd}. The receiver
   * holds its own copy once this returns. If the send fails, {@code fd} is left open.
   *
   * @param path the path the receiver bound with {@link #bindFdReceiver}
   * @param fd the fd to send
   * @throws java.io.IOException if the send fails
   */
  public static native void sendFdAndClose(String path, int fd);

  // ---- Attributes ----

  /** {@code cudaMemPoolAttrReleaseThreshold}. */
  public static final int MEM_POOL_ATTR_RELEASE_THRESHOLD = 4;
  /** {@code cudaMemPoolAttrReservedMemCurrent}. */
  public static final int MEM_POOL_ATTR_RESERVED_MEM_CURRENT = 5;
  /** {@code cudaMemPoolAttrReservedMemHigh}. */
  public static final int MEM_POOL_ATTR_RESERVED_MEM_HIGH = 6;
  /** {@code cudaMemPoolAttrUsedMemCurrent}. */
  public static final int MEM_POOL_ATTR_USED_MEM_CURRENT = 7;
  /** {@code cudaMemPoolAttrUsedMemHigh}. */
  public static final int MEM_POOL_ATTR_USED_MEM_HIGH = 8;

  /**
   * {@code cudaMemPoolGetAttribute} for a 64-bit attribute of the pool at {@code memPoolHandle},
   * one of the {@code MEM_POOL_ATTR_*} values.
   */
  public static native long getMemPoolAttribute(long memPoolHandle, int attr);

  /**
   * {@code cudaPointerGetAttributes(ptr)} as {@code {rc, type, device}}. {@code rc} is the
   * {@code cudaError_t} (0 is success), {@code type} the {@code cudaMemoryType} (0 unregistered,
   * 1 host, 2 device, 3 managed) and {@code device} the owning device, -2 when there is none.
   * A failed lookup is returned in {@code rc}, not thrown.
   */
  public static native long[] pointerAttributes(long ptr);
}
