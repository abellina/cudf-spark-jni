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

import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.RmmCudaAsyncMemoryResource;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class IpcMemUtilsTest {

  @TempDir
  Path dir;

  /** What {@code fd} refers to in this process, e.g. "socket:[1234]". */
  private static String target(int fd) throws IOException {
    return Files.readSymbolicLink(Paths.get("/proc/self/fd/" + fd)).toString();
  }

  private static boolean isOpen(int fd) {
    return Files.exists(Paths.get("/proc/self/fd/" + fd));
  }

  @Test
  void sentFdArrivesAsADuplicateAndBothEndsAreReleased() throws Exception {
    String receiverPath = dir.resolve("recv.sock").toString();
    String otherPath = dir.resolve("other.sock").toString();
    int receiver = IpcMemUtils.bindFdReceiver(receiverPath);

    // Any open fd will do as the payload: another bound socket.
    int payload = IpcMemUtils.bindFdReceiver(otherPath);
    String payloadTarget = target(payload);

    IpcMemUtils.sendFdAndClose(receiverPath, payload);
    assertFalse(isOpen(payload), "sendFdAndClose closes the sent fd");

    int received = IpcMemUtils.receiveFdAndClose(receiver, receiverPath);
    try {
      assertEquals(payloadTarget, target(received));
      assertFalse(Files.exists(Paths.get(receiverPath)), "the receiver path is removed");
    } finally {
      Files.deleteIfExists(Paths.get(otherPath));
    }
  }

  @Test
  void bindReplacesAStaleFile() throws Exception {
    Path p = dir.resolve("stale.sock");
    Files.write(p, new byte[] {1});
    int receiver = IpcMemUtils.bindFdReceiver(p.toString());
    int payload = IpcMemUtils.bindFdReceiver(dir.resolve("p.sock").toString());
    IpcMemUtils.sendFdAndClose(p.toString(), payload);
    int received = IpcMemUtils.receiveFdAndClose(receiver, p.toString());
    assertTrue(received >= 0);
  }

  @Test
  void sendToAnUnboundPathThrowsAndLeavesTheFdOpen() throws Exception {
    int payload = IpcMemUtils.bindFdReceiver(dir.resolve("p.sock").toString());
    String before = target(payload);
    assertThrows(IOException.class,
        () -> IpcMemUtils.sendFdAndClose(dir.resolve("nobody.sock").toString(), payload));
    assertEquals(before, target(payload));
  }

  @Test
  void pathTooLongIsRejected() {
    StringBuilder sb = new StringBuilder(dir.toString()).append('/');
    while (sb.length() < 200) {
      sb.append('x');
    }
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.bindFdReceiver(sb.toString()));
    assertThrows(IllegalArgumentException.class, () -> IpcMemUtils.sendFdAndClose(sb.toString(), 0));
  }

  @Test
  void copiesBetweenAWrappedDevicePointerAndPageableHostMemory() {
    int n = 1 << 20;
    try (HostMemoryBuffer src = HostMemoryBuffer.allocate(n, false);
         HostMemoryBuffer dst = HostMemoryBuffer.allocate(n, false);
         HostMemoryBuffer after = HostMemoryBuffer.allocate(n, false);
         DeviceMemoryBuffer owner = DeviceMemoryBuffer.allocate(n)) {
      byte[] expected = new byte[n];
      for (int i = 0; i < n; i++) {
        expected[i] = (byte) (i * 31 + 7);
      }
      src.setBytes(0, expected, 0, n);

      // A device pointer imported from another process has no buffer that owns it here.
      // fromRmm with no rmm::device_buffer wraps the address without taking ownership.
      // copyFromMemoryBuffer copies with cudaMemcpyDefault.
      try (DeviceMemoryBuffer peer = DeviceMemoryBuffer.fromRmm(owner.getAddress(), n, 0)) {
        peer.copyFromMemoryBuffer(0, src, 0, n, Cuda.DEFAULT_STREAM);
        dst.copyFromMemoryBuffer(0, peer, 0, n, Cuda.DEFAULT_STREAM);
      }
      byte[] actual = new byte[n];
      dst.getBytes(actual, 0, 0, n);
      assertArrayEquals(expected, actual);

      // Closing the wrapper did not free the device memory.
      after.copyFromMemoryBuffer(0, owner, 0, n, Cuda.DEFAULT_STREAM);
      after.getBytes(actual, 0, 0, n);
      assertArrayEquals(expected, actual);
    }
  }

  @Test
  void pointerAttributesOfDeviceAndUnregisteredHostMemory() {
    try (DeviceMemoryBuffer dev = DeviceMemoryBuffer.allocate(256);
         HostMemoryBuffer host = HostMemoryBuffer.allocate(256, false)) {
      long[] d = IpcMemUtils.pointerAttributes(dev.getAddress());
      assertEquals(0L, d[0]);
      assertEquals(2L, d[1]);
      assertTrue(d[2] >= 0);
      long[] h = IpcMemUtils.pointerAttributes(host.getAddress());
      assertEquals(0L, h[0]);
      assertEquals(0L, h[1]);
    }
  }

  @Test
  void memPoolAttributes() {
    long size = 64L << 20;
    try (RmmCudaAsyncMemoryResource mr = new RmmCudaAsyncMemoryResource(size, size,
        RmmCudaAsyncMemoryResource.HandleType.NONE)) {
      long pool = mr.getPoolHandle();
      assertNotEquals(0L, pool);

      // RMM allocates the initial size and frees it, and the release threshold of the same size
      // keeps it reserved. So the pool holds at least size bytes, uses none, and once used size.
      long releaseThreshold =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_RELEASE_THRESHOLD);
      long reservedCurrent =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_RESERVED_MEM_CURRENT);
      long reservedHigh =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_RESERVED_MEM_HIGH);
      long usedCurrent =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_USED_MEM_CURRENT);
      long usedHigh =
          IpcMemUtils.getMemPoolAttribute(pool, IpcMemUtils.MEM_POOL_ATTR_USED_MEM_HIGH);
      assertEquals(size, releaseThreshold);
      assertTrue(reservedCurrent >= size);
      assertTrue(reservedHigh >= reservedCurrent);
      assertEquals(0L, usedCurrent);
      assertTrue(usedHigh >= size);
    }
  }
}
