DistrubOcean 
============

**University of Pennsylvania, CIS 5650: GPU Programming and Architecture Final Project**

 Veer Kakar
  * [LinkedIn](https://www.linkedin.com/in/VeerKakar), [personal website](https://veerkakar17.github.io/PortfolioWebsite)

 Baron Ping-Yeh Hsieh
  * [LinkedIn](https://www.linkedin.com/in/baron-ping-yeh-hsieh-976376290/), [Github](https://github.com/baronhsieh2005)
* Tested on: Linux Fedora 44 (Dual Boot from Windows 11 Laptop), Intel Ultra 9 275HX, NVIDIA 5070 laptop + Google Chrome 158.0 on Windows 11, AMD Ryzen 9 7940HS w/ Radeon 780M Graphics, 16GB RAM, NVIDIA GeForce RTX 4060 Laptop GPU (Baron)

![](images/full-client.gif)
![](images/global-glint.gif)

# Overview

## Project Goal
This project is focused on making a general system that allows multiple users to **view** and **interact** with the same large scale simulation in an **efficient** manner. This is attempting to solve a general problem that can be applied to many different AR/VR/Multiplayer game settings. In specific, this is focusing on giving access to a common complex, large-data system  via multiple lower-end systems that couldn't handle simulating the whole thing Peer to Peer amongst themselves.

For this specific implementation, we focused on a common simplistic simulation algorithm called the **Boids Flocking** simulation. This is described in the next section in more detail, but was chosen as it's a simple simulation with an easy to generalize concept, that still results in expensive computation when scaled up. 

## Background: Boids Simulation

![](images/boids-demo.gif)

The origin for this project is based on a Boids Flocking simulation, where each particle represents a single "boid". Every update, their velocity is updated according to 3 rules: cohesion (tendency to group up with other boids), separation (tendency to keep a certain distance from other boids), and alignment (tendency to move in the same direction as nearby boids).

A standard implementation of this in CUDA works by splitting up the 3D region into a uniform grid. It first determines which grid cell each boid is in, computes that index, and then uses the `Thrust` library to sort all boids by this index. Doing this, boids in a cell will be sequential in memory, so we can determine grid cell boundaries and only check for velocity updates from boids in nearby grid cells. This prevents a naive case of checking each boid against every other boid.

## General Architecture

This project has 3 primary parts, consisting of a CUDA Server, WebGPU clients (run specifically on Phones), and networking to bridge the gap.

### CUDA Server
This is the host computer with a dedicated GPU that is responsible for running the entire simulation computations, and receives position information from each phone. It then treats each as a virtual camera, so it can cull for each camera and create compressed packets to allow each phone to only recieve parts of the simulation directly associated with them.

### WebGPU Clients
For these, to allow use of WebGPU and WebXR for rendering and 6DoF positional data in the web, we specifically focused on Android phones. This is because IOS has additional barriers to prevent giving 6DoF access without a dedicated app.

Each of these clients are responsible for receiving update packets from the server with how each boid has changed and which boids are new on screen, and then uses interpolation to move them between updates, allowing each phone (which is computationally much weaker) to render part of the overall simulation by just interpolating (which is very cheap).

Each phone is also responsible for periodically sending back position and rotation information back to the CUDA Host to allow it to update the virtual camera. For basic AR integration, each particle (represented as Fish for our example) is rendered ontop of the phone's Camera, with a post processing effect to make it appear underwater.

## How to Run

The steps below run the full AR demo with one Windows host and one Android phone. The host runs the CUDA simulation, while the phone receives and renders its visible fish. Start with one phone, then increase the participant count if needed.

All host commands use **PowerShell** and start from the repository root (the folder containing `CUDA-server`, `webgpu-client`, and `deploy`).

### Requirements

* **Host:** Windows x64, an NVIDIA GPU with a compatible driver, and the [CUDA Toolkit](https://docs.nvidia.com/cuda/cuda%2Dinstallation%2Dguide%2Dmicrosoft%2Dwindows/), including CCCL and Visual Studio integration. Our Windows setup used CUDA 13.3 and Visual Studio 2022 / MSVC 19.44.
* **Build tools:** Visual Studio 2022 with **Desktop development with C++**, a Windows SDK, CMake 3.24 or newer, and [vcpkg](https://learn.microsoft.com/en%2Dus/vcpkg/get_started/get%2Dstarted). The Windows graphics dependencies are already included in the repository.
* **Web tools:** [Node.js](https://nodejs.org/en/download) 22.12 or newer and [Caddy 2](https://caddyserver.com/docs/install), with `npm.cmd` and `caddy` available in the terminal.
* **Phone:** An [ARCore compatible Android phone](https://developers.google.com/ar/devices) with Google Play Services for AR and Chrome supporting the WebXR/WebGPU binding. We used Pixel 4a / Pixel 9 devices with Chrome 147 or newer and the flags listed below.
* **Network:** The host and phone must be able to reach each other on the same local network. A network with device isolation enabled will block the demo even if both devices have internet access.

### 1. Build the project

Open **Developer PowerShell for Visual Studio 2022** at the repository root. Enter the location of your vcpkg installation when prompted, then install the networking dependency and build both parts:

```powershell
$env:VCPKG_ROOT = Read-Host "Path to your vcpkg folder"
& "$env:VCPKG_ROOT\vcpkg.exe" install boost-beast:x64-windows
cmake -S CUDA-server -B build/host -G "Visual Studio 17 2022" -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" "-DCMAKE_PREFIX_PATH=$env:CUDA_PATH" -DVCPKG_TARGET_TRIPLET=x64-windows -DDISTRIBUOCEAN_ENABLE_NETWORK=ON
cmake --build build/host --config Release --parallel
npm.cmd --prefix webgpu-client ci
npm.cmd --prefix webgpu-client run build
```

Wait for both builds to finish successfully before continuing. The host executable is written to `build/host/bin/Release/cis5650_boids.exe`, and the browser files are written to `webgpu-client/dist`.

The networking option must be enabled because it defaults to off in [CMakeLists.txt](CUDA%2Dserver/CMakeLists.txt). If CMake cannot find CCCL, add `"-DCCCL_DIR=$env:CUDA_PATH/lib/cmake/cccl"` to the configure command (or use the directory containing your installed `cccl-config.cmake`).

### 2. Start the host and website

Keep the following **two terminals** running for the demo. Open each one at the repository root.

**Terminal 1: CUDA host**

```powershell
Push-Location CUDA-server
try {
    & ..\build\host\bin\Release\cis5650_boids.exe --network-auto-start 1 8765
}
finally {
    Pop-Location
}
```

Running from `CUDA-server` lets the host find its shader files. The command requests **one phone** and uses backend port **8765**. A message beginning with `Listening on 127.0.0.1:8765` means it is waiting for the phone to become ready.

**Terminal 2: HTTPS website**

Run `ipconfig` and use the IPv4 address of the host's active network adapter when prompted:

```powershell
ipconfig
$env:DISTRIBUOCEAN_SITE = Read-Host "Host IPv4 address shown by ipconfig"
$env:DISTRIBUOCEAN_BIND = "0.0.0.0"
$env:DISTRIBUOCEAN_BACKEND_PORT = "8765"
caddy run --config deploy/Caddyfile --adapter caddyfile
```

Caddy serves the built website on port **8443** and forwards `/ws` to the CUDA host. Allow Caddy through Windows Firewall on the network used for the demo so the phone can reach TCP port 8443. The configuration is in [deploy/Caddyfile](deploy/Caddyfile).

### 3. Prepare the phone

This setup is only needed once per phone / host certificate.

**Enable the XR features.** Open the following addresses in Chrome, set both flags to **Enabled**, and relaunch Chrome:

* `chrome://flags/#webxr-projection-layers` (WebXR Layers / WebXR Projection Layers)
* `chrome://flags/#webxr-webgpu-binding` (WebXR/WebGPU Binding)

**Trust the host's certificate.** Caddy creates a local certificate authority when it first starts. With the default Windows [data directory](https://caddyserver.com/docs/conventions#data%2Ddirectory), its public root certificate is:

`%APPDATA%\Caddy\pki\authorities\distribuocean-demo\root.crt`

Copy that `root.crt` file to the phone (for example, through USB). In Android Settings, search for **Install a certificate**, choose **CA certificate**, and import the file. The website should then open without a certificate warning, which is required for the AR session.

### 4. Connect and run

1. On the phone, open `https://HOST_IP:8443/network/`, replacing `HOST_IP` with the address entered in Terminal 2.
2. Leave **Host WebSocket URL** at its automatically filled value, `wss://HOST_IP:8443/ws`.
3. Tap **Connect** and grant the requested AR / camera permissions.
4. Once the phone is ready, the host prints `Streaming started` and the fish appear in AR. Move the phone to change the viewpoint.

For another run after a disconnection, restart the CUDA host and reload every participating phone. Caddy can keep running. If the host's network address changes, restart Caddy with the new address and use that address in the phone's URL.

### Configuration Options

**Number of phones.** In `--network-auto-start 1 8765`, replace `1` with the number of participating phones. Every phone opens the same page and presses **Connect**. Streaming starts only after all requested phones are ready, so use `1` for the first run.

**Client options.** Add these to the phone's URL, then reload the page for a new session:

| Option | Default | Effect |
| --- | --- | --- |
| `meshLod` | `welded` | Mesh quality: `reference`, `welded`, `medium`, or `low`. Lower levels reduce the triangle count. |
| `interpolate` | `1` | Set to `0` to disable interpolation between network updates. |
| `swim` | `1` | Set to `0` to disable the procedural tail motion. |

For example, `https://HOST_IP:8443/network/?meshLod=medium&swim=0` uses the medium meshes with tail motion disabled. Restart the host before reconnecting, since the stream requires a fresh session.

**Host options.** These are defined in [CUDA-server/src/config.h](CUDA%2Dserver/src/config.h). Changing them requires rebuilding the host with `cmake --build build/host --config Release --parallel` from the repository root.

| Setting | Default | Effect |
| --- | --- | --- |
| `N_FOR_VIS` | `200000` | Total number of simulated boids. |
| `MAX_BOIDS_PER_PHONE` | `20000` | Maximum number of client slots per phone. |
| `NETWORK_UPDATE_INTERVAL_SECONDS` | `1.0 / 20.0` | Target interval between network updates (20 updates per second). |
| `SIMULATION_TYPE` | `GRID_SIMULATION` | Choose `GRID_SIMULATION` or `GLINT_SIMULATION`. |
| `CULLING_TYPE` | `GPIC_CULLING` | Choose `NAIVE_CULLING`, `GPIC_CULLING`, or `GPIC_GLINT_CULLING`. |
| `CULL_TYPE` | `DIST_VIEW` | Visibility rule: `DIST_VIEW`, `DIST_SPHERE`, or `MIXED`. |
| `VISUALIZE` | `1` | Set to `0` to disable the host's OpenGL preview. |

The target network update rate is separate from the phone's render FPS. For a lighter demo, reduce `N_FOR_VIS` / `MAX_BOIDS_PER_PHONE` on the host or select `meshLod=medium` / `low` on the phone.


## Feasibility Probe

One issue that came up with this idea originally was that, relative to everything else, networking is very slow, and modern phones are extremely powerful. Due to this, there may never be a case where the CUDA side becomes a bottleneck, and networking may always be the limiting factor. In order to investigate if this is true and whether our project has a practical use case, we did some benchmarking.
Note as well that all of this was part of an initial proposal, so some numbers and plans have changed since this (such as our exact compression algorithm). This was meant to serve as a proof of concept showcasing that, with one algorithm (even if it is not optimal) we are still able to create a realistic problem that we can solve.

### Networking Limitations

We first investigated how much data we could realistically send from the CUDA server to each phone. Playing off the idea that boids naturally flock together over time, we proposed a compression scheme that groups boids with similar positions and rotations, allowing individual boid data to be represented relative to their flock.

| Metric | Size |
| --- | ---: |
| Uncompressed Boid | 25 bytes |
| Compressed Boid | 5.5 bytes |
| Additional Data per Flock | 26 bytes |
| Effective Size per Boid (25 Boids/Flock) | 6.54 bytes |
| Overall Data Reduction | 73.84% |

Using Penn's Wi-Fi as a baseline, we measured approximately **18.5 MB/s** of bandwidth from a computer to a phone. Given our proposed compression scheme and a network update rate of 20 Hz, we estimated the following:

| Number of Phones | Estimated Boids per Phone |
| ---: | ---: |
| 1 | 138,000 |
| 2 | 69,000 |
| 3 | 46,000 |
| 5 | 27,600 |
| 7 | 19,714 |

This assumes that data is sent independently to each phone. We also considered using UDP Multicast to reduce redundant transmissions between phones, but did not benchmark this due to its more variable behavior.

### Mobile Computational Limitations

To compare these networking limitations with the computational limitations of phones, we created a preliminary WebGPU implementation of the Boids Flocking simulation and ran it directly on an iPhone.

At around **17,000–18,000 boids**, we saw a significant drop in performance, with framerates falling below 20 FPS and additional stuttering.

Comparing this to our networking benchmarks, we estimated that we could theoretically support around **7 phones**, each receiving more boids than a single phone could smoothly simulate and render on its own.

### Implications for Our Project

These results showed that networking would not necessarily prevent our system from providing a benefit over running the simulation directly on each phone. Additionally, phones would only need to receive and render the subset of the simulation visible to them, while the CUDA server could simulate a significantly larger number of boids.

More importantly, as we increase the computational complexity of the simulation itself, the amount of data that needs to be sent over the network does not necessarily increase. This means that the benefits of our architecture could become even more significant for simulations more computationally expensive than Boids Flocking.

This gave us a basis for continuing with the project and focusing our optimizations on the CUDA simulation, multi-camera culling, and efficient packet creation and transmission.

Architecture
============

# CUDA Server

## Overall Pipeline

![](images/cuda_pipeline.png)

## Network Packet Creation

### Design Goal

As discussed in the feasibility probe, sending all visible boids' position and velocity data each frame is extremely costly and would scale poorly with boid and phone count. In order to fix this, we create a seperate view for aech phone, keep a limited set of boids in stable client-side slots, and send position changes for boids the phone already has on screen. New boids recieve a compressed initialization record and stable index slot for while it remains on screen, and removed boids are marked so the client can cleaar their slots.

### Compressed Format

![](images/compressed-boid-records.png)

Our compression format relies on 2 main packet buffers: the `UpdateBoidData` and `NewBoidData` packets.

#### NewBoidData

This packet contains initialization data for a boid that has newly appeared in view this frame that was not there in the previous one. Each entry is 6 bytes.

Firstly, each entry contains a compressed initial position relative to the camera. Given we have 2 different culling types (view frustum and spherical distance, or a hybrid mix of both) described in more detail in the culling section, our very first bit corresponds to a flag of which distance type we are using.
If the bit corresponds to View Frustum, the packet consists of 1 Byte for x and y position, where it splits the XY plane into a grid of 255 positions each, and then 2 Bytes for the Depth/Z position.

After this, the rest of the first 2 bytes (15 bits excluding initial boolean) corresponds to an index into the Update Boids packet for subsequent updates. This is because our compression algorithm relies on the fact hat, once a boid appears on screen, until it leaves the screen and it's information will always appear in the same slot in the Update array, saving us from sending additional bytes noting a stable id for each boid.

#### UpdateBoidData

This packet uses the assumption mentioned above to store just 6 Bytes per boid as well. Each entry consists of 2 bytes for a position delta in all 3 axes since the last update.
This is done by dividing the world units moved in each direction by a scalar, tuned to the heuristic max distance a boid could have moved that is constant for the simulation. This is agreed upon with the Client, so it allows them to easily decode this and get an approximated current position.

If there is currenlty no boid associated with this slot, we instead store a free marker (which is noted by 6 bytes of 0xFF).

It is worth noting that for the rest of this section, when we refer to a "slot" in the packet, we are referring to a single 6 byte position that has been either associated with a specific boid from last update, or is free and is currenlty unassociated with any boid.

#### Results

After using this compression algorithm, compared to a standard 24 bytes per boid (12 bytes for position and velocity direction), we get the following comparison showcasing how much space we saved:
![](images/packet-size-chart.png)

### Per-Phone State

For each phone/virtual camera, we want them to have their own persistent view of the data. To do this, we created the following primary buffers:
- `boidUpdatePackets`: Device side packets containing position deltas of each boid from this slot in the last frame.
- `boidNewPackets`: Device side packets containing new-boid initialization records and destination slot for subsequent updates.
- `boidSlotInPacketByPhone`: 2D Array mapping a stable boid ID to it's slot in each phone, set to -1 if the boid is currently not assigned to a slot.
- `boidIdBySlotInPacket`: Reverse map of the previous array, storing stable boid ID currenlty occupying each slot, with UINT32_MAX representing no boid.
- `clientPositionsByPhone`: Position the server expects the client to have reconstructed for each slot. Used for drift correction.
- `packetEpochsByPhone`: Tracks epoch (increased by one each update) each slot of each phone was last selected. Slots from previous epocs must be no longer inside the corresponding camera's visible range, so this allows us to easily find slots to remove.

#### Snapshot Simulation State

Firstly, in order to allow our simulation to overlap with packet creation (described more in the Simulation + Network Concurrency section), we capture a snapshot of the simulation state when we are ready to create a new packet, and then use this for the whole pipeline while the simulation continues.

For the standard Uniform Grid implementation, the snapshot captures the following:
- Position Array
- Stable Ids (as boids get sorted each frame, so relative ordering is not the same between snapshots)
- Camera Data
- Grid Cell start/end indices (to determine which boids are in which cell)

For the GLINT simulation implementation, we instead capture a different snapshot of the tree's leaves and corresponding boids (described more in the GLINT section).

#### Per-Phone Culling

For this step, our original naive implementation copmared each boid against each virtual camera, and then appended to a survivor buffer (via atomicAdds) per phone if this boid is in this camera's view.
This was replaced by the efficient G-PICS style culling algorithm described in the G-PICS section.

Additionally, since we want to support users moving their camera in a circle fast without having too much input delay, we added support for 3 different culling methods.
![](images/compression-algs.png)
1. View Frustum: We cull a boid if it is outside the view frustum of this camera, meaning it is not visible.
2. Spherical Distance: We cull a boid if it is outside a specified distance from the camera in any direction (creating a sphere of boids around them)
3. Hybrid: We cull a boid only if it is not in the view frustum and it is not within a smaller spherical distance from the camera.

We generally tested with the hybrid approach as this allows us to optimize the most relevant visible information (inside the frustum), while still providing some boids around the camera in case of quick turning, so there will not be any delays with no visible fish on screen in this scenario.

#### Process selected boids

This kernel is launched over all boids and all cameras, using a 2 dimensional launch. This considers 2 cases.
- Case 1: This boid has a position in the boid id to slot mapping, meaning it was in this phones packet last update. Therefore we just set this slot in the packet to a compressed position delta from last update. We update the epoch to current time as well.
- Case 2: This boid does not have a position in the boid id to slot mapping for this phone, meaning it's a new boid in the phone's view. Therefore we markthis boid via a new boid map, noting it for computation in a later kernel.

##### Drift Correction

Since we are heavily compressing the data (from 4 byte floats for each axis to 2 bytes for each axis), we will inevitably lose some information. Over time, this could result in some drift if a boid remains on screen for a long time. To account for this, everytime we calculate the position deltas from last frame, instead of using the actual old position data, we use a special one calculated each frame by decompressing the compressed position delta and adding it to the buffer.
This means that, every frame, this buffer stores the corresponding position decoded by the actual phone client, so our position data will give it an offset to get as close to the new current value taking that into account.

#### Populating new boids

##### Clear stale slots

After determining which boids are still in view from last frame, we launch a kernel over all update packet slots and all phones, and clear (mark as removed) every slot which has an epoch earlier than the current time (as it has been removed since last frame).
While doing this, we also create a map of free slots for use in the next kernel.

##### Build free-slot and new-boid lists

Next, in order to determine which free slots exist for each phone for placing our new boids at, we stream compact each phone's survivor array.
Our original implementation launched one stream compaction for each phone, which ended up being a big bottleneck, so we optimized this via batched stream compaction described in the Initial Performance Optimizations section.

Additionally, ontop of knowing which slots are free, we also need to know which slot to place each new boid at. To do this, we added into the batched stream compaction our new-boid map as well.

##### Assign and encode new boids

After building a list of all free boid slots, we then need to create our new boids packet. To do this, we launch another 2D kernel over all boids and all phones.

To start, we to associate the ith compacted new boid with the ith compacted free slot in the phone's packet. We then need to populate the initialization data as follows.
We consider 2 cases, for if this is within the view or within the spherical distance (either based on culling type or which it's included in for hybrid). 
For the view frustum, we split the visible range of the camera into 1 byte (255) positions in the x and y plane, and then 2 bytes (65535) positions from camera to max depth (z direction). 
For the spherical culling, we keep the 2 bytes (65535) positions from camera to max depth, and then represent the other directions via polar and azimuth rotation (represented via 1 byte each as well with 255 different angles each).

#### Determine payload lengths

After building all the packet arrays, we run a final kernel to determine each phone's new and update packet lengths for use when sending the packets over.

### Initial Performance Optimizations

#### Batched Stream Compaction

![](images/batched-stream-compaction.png)

One major slowdown mentioned was the free slot's per-phone stream compaction. In order to reduce the kernel invocation overhead, we created a one-kernel batched stream compaction. This was created using the `Cub` library's per-block scan implementation inside our kernel.
We therefore created a 3D kernel invocation, over the packet boid slots, phones, and size 2 for which array is being stream compacted. By tuning the block size to only one array type (free list or new-boid map) and one phone, this allowed us to treat it as many per block scans, which was per-phone and per-array.
Since each array could be greater than a block in size, we then do a scan over the sum totals of each block (stored during the original scan). It suffices to just do this once and not recursively given max size of our phone buffers.
After this, we can do our final 3D scatter into our output array, making sure that our offset is taken by the sum of that index and the block's index in the block total array as an offset.

By doing this, we were able to greatly speed up the overall performance by over 14%.

#### Removed per-phone distance sorting

In our original pipeline, before this, instead of directly appending the first visible boids we find up to the maximum with atomicAdds, we instead determined distance from camera in the culling kernel and marked culled boids as distance infinity. We then did one thrust sort over every phone. However, this ended up being a huge bottleneck and hurt the performance, so we replaced it with the pipeline described above.
While if we have more boids than space in our buffer, this will result in us getting an arbitrary set instead of the closest set, in practice this did not end up being an issue. This saved us a significant amount of computation and, since most packets did not fill up and, if they did, a very small number of boids flickering in and out would be unnoticable, we decided this would be worth the tradeoff.

#### Combined culling and survivor selection

As mentioned previously, when culling we use atomicAdds to determine index and then append each surviving boid directly to this list. 
After removing the distance sorting described above, we started by using just a survivor map and using this to stream compact our resulting survivor arrays. However, as seen with the first optimization, multiple stream compactions scaling with number of phones can be computationally expensive. Due to this, once we replaced our culling with G-PICS and were able to additionally reduce the amount of atomicAdds as described in the G-PICS performance optimizations, the atomicAdd method combining these 2 steps ended up being much more efficient.

### Simulation + Network Concurrency

The last optimization we added was intended to boost simulation steps/s. Originally, instead of creating a snapshot, once we were ready to create a network packet, we halted the simulation until the packet was sent and then continued the simulation. In order to prevent this buffering, we looked into CUDA Streams and CPU Multithreading. This gives us the synchronization pipeline showcased in the diagram above.

Firstly, we created seperate CUDA streams for simulation and network packet creation to allow these to run asynchronously with respect to each other. In order to make sure there are no data races, we create a snapshot of the simulation before creation as described above.

Next, we created 3 types of threads: the Simulation Thread, the Packet Creation thread, and the per-phone Packet Sending thread.
For the general workflow, our simulation thread computes everything up to but before the velocity updates (ensuring the grid or tree is properly updated), and then checks if it is ready to create a new packet (triggered once a packet is finished being made and there are no threads still sending out network data). This is done by using a shared boolean variable between the Simulation and Packet Creation thread, where the Simulation thread locks a mutex around this boolean (which is set to true by the Packet Creation thread when it is done with the previous packet), and then the simulation thread will create teh snapshot and "wake up" the Packet Creation thread.

In order to ensure the Packet Creation thread is blocked (and not busy waiting) until the simulation has finished the step and created the snapshot, we used a Binary Sempahore with value 0. This allows a thread to try and aquire it, blocking as there are already 0 open slots, and then is woken up when another thread calls Release on this same semaphore.

After waking up, the Packet Creation thread will go through the pipeline specified above. Once this is done, it will cudaMemcpy all packets from device (the GPU) over to host (the CPU), and will then wake up each phone's Packet Sending thread (which is done via per-phone binary semaphores as well), which will actually send out the network packets to each phone, described in more detail in the Networking section.

After waking up each Packet Sending thread, the Packet Creation thread will let the Simulation thread know it's ready to make a new packet to ensure the next packet is ready by the time the threads are done sending. This is done by aquiring that same mutex from before and updating the boolean variable.

The only remaining synchronization is to ensure the Packet Creation thread does not try to wake up the Packet Sending threads or override the host-side packet buffers until all packets are finished sending. To do this, we used a std::latch. This allows our simulation thread to, after creating the next packet before cudaMemcpy'ing the packets to host, block itself until all Packet Sending threads are done. In specific, we initialize the latch each step with a count equal to number of phones. Then, each phone thread can call a function to reduce the count of this latch by 1 once it is done sending all the information and, if the latch is not at 0 by the time the Packet Creation thread reaches the specified point, it will block until this condition is true.

By doing all these, we were able to maximize the CPU and GPU utilization by ensuring that our simulation is always running, we are always sending out network updates, and our network packets are ready by the time each network packet has finished being sent out.

## Optimized Multi-Camera Culling (G-PICS)

### What is G-PICS?

GPU-Based Parallel Indexing for Concurrent Spatial Query Processing (G-PICS) is a paper for optimizing processing of multiple concurrent spatial queries. In this context, a spatial query is asking how many objects (particles/boids in this case) overlap with a specific region (visible by a camera in this case). 
For the rest of the GPICS section, we will be referring to camera visibility. For our implementation, we are applying this paper to optimizing culling of a large particle simulation for multiple virtual cameras concurrently.

To start, the naive implementation was to do a kernel over all boids, and then check for each which cameras they overlap with, and atomicAdd themselves to that respective list. 
For G-PICS, we split this into 2 different kernels, with the flow represented by the diagram here from the paper:

![](images/gpics-culling.png)
(citation for paper can be found in Credits section)

The first kernel determines which cameras can see each grid cell, and then the second kernel uses this information to create the actual output lists. We will go more into detail on both of these in the following 2 sections.

The overall pipeline is showcased below:
![](images/gpics-pipeline.png)

#### Registration Kernel

To start, it's important to note what we consider a "cell". For the initial implementation, we use the original boid coherent grid cells, and for the second implementation we use leaves of a special Octree described in the GLINT section.

This kernel parallelizes over each grid cell and each camera with a 2D launch, and then checks if this camera's view overlaps with any part this cell. If so, it atomicOrs into a visibility bitmap (where visibility from camera i is represented by the ith bit as 1). This was used instead of a standard atomicAdd survivor list as it reduced contention and improved performance.

#### Processing Kernel

This second kernel's initial implementation launched with one block per each grid cell, and then one thread per camera. This allows the positions of each boid in this cell to be loaded into shared memory, and then atomicAdd's boids to each camera's output list if visible. If there are no cameras that can see this cell, then we skip this cell.

This was followed directly from the paper, but after comparing with the naive method this ended up being much less efficient (shown in the performance comparisons section). To do this, I used 2 main performance optimizations highlighted below to replace the corresponding parts of the original.

##### Warp per query
The first optimization was optimal due to our camera count being much less than our boid count for this simulation. This means that we often would have more threads in a block than cameras overlapping with this cell.

However, this brings up 2 additional complications: we may have less warps per block than cameras overlapping in some cases, and we can't allocate shared memory equal to number of boids noting each cell has a variable amount. Due to this, the overall flow ended up as mentioned below.

We first have every thread/warp cooperate on loading boid positions into shared memory. To account for the variable amounts, we use a set tile size, where we load up to that amount and consider the rest of the algorithm on the first tile_size boids. We then do this for each tile_size boids until we have considered all boids in this cell (and synchronize before/after loading each time).

For each tile size, we then have each warp cooperate on this tile's boidis on a single camera. After finishing, they step over warpsPerBlock cameras to traverse the next without needing synchronization. For each one, we use a similar method where each thread considers a singular boid (starting with their index in the warp), and then step over threadsPerWarp boids each time.

After this, for each boid that is within each camera's range is added to the survivor list using the method described in the second optimization below.

##### Reducing AtomicAdds

The second optimization is regarding the final atomicAdd in the second kernel. Since this was found after profiling to be a major point of contention, as every thread in each warp corresponding to this camera in each block could try to access this at the same time, so we did some additional syncs to optimize this.

To do this after determining survivors, instead of directly adding, we do a ballot sync over the warp to get a mask of which thread has a boid to add. Then we have only the 0th thread in a warp to atomicAdd that many slots to the end of the survivor array. This will then only get contended by one warp per each block, as opposed to every thread in one warp of each block.

After this atomic add, we use a shuffle sync to share the first free index allocated in the survivor array with all threads in this warp, and use popc to give the ith surviving thread their offset to place their boid's index.

The reason we decided to do the tile creation loop first and then the warps walking over cameras is to allow every thread to collaborate on populating the shared memory, even if they don't have work to do in this iteration of the loop.

##### Performance Analysis

After adding both of these optimizations, the performance can be seen in this graph below (with Naive culling as a baseline):
![](images/culling-warp-optimized.png)

As we see here our original implementation directly from the paper was suprisingly slower than our naive culling, but after adding Warp per query and reducing AtomicAdds, we have a very significant speedup.

## Optimized Dynamic Updating Octree (GLINT)

### Why GLINT over G-PICS Tree?

While the previous section described the G-PICS culling algorithm, the second half of that paper described, instead of using our default Boids Uniform Grid, creating a special Octree optimized for spatial locality of leaves. While this would make culling more efficient, the drawback they highlight is that updating the topology, while an algorithm is described to do so, is explained to be less optimized. In a simulation like Boids where particles are constantly moving and shifting around very fast, this would be an issue.
To counter this, I decided to use a different tree from a paper called GLINT, which optimizes for efficient topology updates and updates between nearby neighbors without rebuilding the whole tree each time.

### What is GLINT

GLINT is a paper describing a 2D Quadtree implementation for contact tracing. The high level idea is to have each person walk down the tree each frame, and place themselves in the corresponding leaf. While doing this, we keep track of what the parent of this leaf corresponding to each person is, so we can use this to determine which leaves contain people that may have come into contact with each person.
After doing this, we can further process the person-parent pairs to determine which leaves are within this person's contact distance. Once this is determined, a final processing step looks at each person-leaf pair, compares them with every other person in that leaf, and updates contact information if necessary. The exact contact tracing portion and how this is detected/maintained will be omitted in this explanation as it is not relevant to our usecase of htis paper, but the idea of determining closeby people that may have interacted with each person mimics determining which boids are within each one's interaction distance, and allows us modify their kernels towards our usecase of updating velocities.

After doing all the updates, GLINT then handling the dynamic resizing. The idea is to check all current leaves and check if any are greater than a certain density threshold. If it is, then we split the leaf into 8 children. After this we do another pass over all parents of leaves, and determine if the sum of people in all children are smaller than a threshold, and then merges all 8 children into one node. 
This topology update is then applied for next frame when the people once again partition themselves by walking down this tree.

In order to view this tree's topology changing in real time, we added a wireframe visualizer, and have showcased 2 examples here:

Global View:
![](images/global-glint.gif)

Local View:
![](images/local-glint.gif)

### Tree Representation in Memory

The following is a diagram from the GLINT paper showing the representation in memory:
![](images/glint-representation.png)

There are 4 main buffers stored on the GPU.
- `node_lst`: Pre-Allocated list of Tree nodes. Each one stores child indices (if not a leaf), partition_idx and size (if leaf), and min/max coords
- `node_stk`: Paired with head and tail pointers giving list of currently unallocated nodes from `node_lst`. Popping and pushing nodes from this stack is done via atomic operations on the head/tail pointers to reserve/free space, and then reading/updating the values there.
- `part_lst`: Pre-Allocated list of partition buffers. Each one consists of an array of Boid indices that are inside of this leaf. 
- `part_stk`: Paired with head and tail pointers giving list of currently unallocated partitions from `part_lst`. Popping and pushing semantics mimic `node_stk`.

While the original paper was using this to represent a 2D quadtree, I extended this to be a 3D Octree to fit the purposes of this simulation.

### Simulation Pipeline

Due to the nature of this paper, we are able to not only maintain this structure for culling, but are also able to replace the Uniform Grid for simulation so we still only have one structure we need to maintain. Given this, the new Simulation pipeline is shown in the diagram here and further elaborated in the following sections.

![](images/glint-simulation-pipeline.png)

### Tree Construction

One detail omitted by this paper is how to construct the initial Octree. To do this, I decided upon a GPU-accelerated bottom-up approach. I went with this as doing so on the GPU given the parallelizabilitly of this algorithm would be much more efficient, and the paper alludes to using a bottom-up approach themselves (without explaining any details about how they did so).

The first part of the construction resulted in creating an initializing our root Node in `node_lst` and initializing our `node_stk` and `part_stk` to include every index, and note the correct head/tail pointers.

The next part of the construction results in creating an initial full octree of depth 5, but without any partitions. This is to prevent a large amount of used up space in the beginning when we likely will need to merge a lot of these.
The original attempt at construction worked by having one large block construct the Octree, sharing work within each layer and synchronizing before moving on to the next one. However, this ended up being much more inefficient than the final solution.
This exact construction is done by hardcoding that each node's index will be sequential within a level and then from one level to the next. This allows each node to determine where they are, set the correct child indices and min/max coords without requiring any synchronization.

After building this, we have each boid walk down the tree (mimicing `Partition`), but without adding to any `partiton` buffers (as there are none yet) and only updating size. We then, from the bottom-up, form the tree's topology by calling our `Merge` one layer at a time.

After this, the only final step is creating a kernel over every node which, if it is a leaf, allocates it a dedicated partition buffer for use. It also adds it to an initial active_leaf map and potential leaf parents map, and then stream compacted to get the initial `active_leaves` and `potential_leaf_parents` arrays (described in more detail in the Active Leaf section).

### Partition

This is the first step of the actual pipeline. This involves having each boid walk down the tree each step and place themselves in their corresponding leaf's partition. This kekrnel works over all boids by just walking down the tree until it finds a leaf, and then doing an atomic add on the node's size to determine the index in the partition to add it's index to.

While doing this, we also keep track of the parent of the closest ancestor of this boid which is greater than the boid interaction distance, and appends it with this boid id to the filter list, and also adds this boid and it's own leaf to the refine list (both explained in greater detail in the next 2 seconds).

### Filter

This kernel happens over all boid-ancestor pairs in the Filter list. The idea is to update the refine list with all leafs that may be within a boid's interaction distance to allow us to do our velocity updates.

This works by giving each block a shared-memory work stack for use, and each work item pairs a single boid with an internal node to examine (done by walking the tree down from the ancestor via a DFS like approach). 
For each node we traverse, we check the minimum squared distance from this boid to the node's bounds and, if it is within the boid's interaction distance, we consider 2 cases.
If this node is another internal node, we want to keep considering it so we add it back to the filter stack.
If this node is a leaf, we want to compare this boid against all boids inside it, so we add this as a boid-leaf pair in the `refine_lst` for refinement. We exclude the leaf containing this boid, however, as we already add this to the `refine_lst` during parition.

### Refinement

This kernel happens over all boid-leaf pairs in `refine_lst`. The idea is to compare all boids with all boids in these nearby leaves to see if they are within the interaction distance, and then computes velocitiy updates.

To start, we first group refinement pairs by leaf. This is done by first counting pairs that contain this leaf (via atomicAdd kernel), a scan to turn these counts into offsets, and then a scatter on the pairs to get contiguous groups. This optimization allows us to utilize shared memory and minimize atomics as described below, and was specially designed for our usecase and was not described in the original paper.

We then launch the kernel with one bloc for each active candidate leaf, and skip leaves without any boids or refinement tasks. After this, we can load all boid ids and positions inside this leaf into shared memory, as with the paper's original method, we found via profiling that the major slowdown was global memory accesses.
After this, each thread processes target boids assigned to a leaf. It considers all boid pairs and, based on comparing squared distances, determines the velocity updates for each of the 3 boid rules described in the Boid backgrounds section. It is important to note that this is done as local accumulations and not to the global data.
We can then use one group oof atomics to add the local partial velocity updates to the total counts. We then use a final kernel to combine each of these contributions and determine the velocity for the next frame, which is used soon after for this frame's movement udpate.

### Split

After doing all the computation, we then get to the Topology update steps. The first one run is Split.
This is parallelized over the Active Leaf list (described 2 sections below this), and checks if this node has a size greater than a certain threshold and is greater than a minimum size (to prevent endless splitting), and decides to split this node.
To do this, it pops 8 values from `node_stk` to populate this node's child list, gives the 0th child its own partition, and then pops 7 values from `part_stk` to populate the rest of them.

### Merge

This is the second step of the Topology update steps. This one is parallelized over the potenial merge candidates list.
This checks every parent of a leaf and, if all children are leaves with a total size less than a certain threshold, it "frees" child nodes by pushing their node idx to the `node_stk`, does the same for all child partitions to `part_stk`, except for the 0th child whose partition it takes.

To prevent a thrashing-like scenario, we also made sure to have a significant gap between this merge threashold and the split threshold.

### Active Leaf and Merge Candidates lists

![](images/glint-leaf-lists.png)

Another detail ommitted by the paper was how to obtain these 2 lists parallized over for Split and Merge. The design we went with is as follows:
First, during construction, this is build initialized as discussed in the `Tree Construction` second.
For every subsequent update, we construct the `active_leaf` and `potential_leaf_parents` off of the previous frame's one.

The relevant buffers we store are as follows:
- `active_leaves`: The current list of active leaves. This is used for `Split` and culling.
- `active_leaves_new`: The new list of active leaves for the next frame. This is used as a ping-pong buffer with the previous one. 
- `potential_leaf_parents`: List of parents where their 0th child is a leaf. This is used for `Merge`
- `new_potential_leaf_parents`: The new list of potential leaf parents for the next frame. This is used as a pint-pong buffer with the previous one.
- `old_leaf_emit`: Decision value for each leaf (from last frame) based on what action was taken (merge, split, none)
- `leafIsFirstChild`: Boolean map for if this leaf is the 0th child of their parent (for constructing potential_leaf_parents)
- `leaf_parents`: Array storing parent node_idx of each leaf in `active_leaf`

Each topology update, we desire to create `active_leaf_new` off of `active_leaf`.
The first step is deciding what changed. This is stored in `old_leaf_emit`. The value in this array corresponds to how many slots in the `active_leaf_new` buffer this leaf should take up. The options are as follows:
- Node Split: 8 (as we want to replace this node with its 8 children indices)
- Node Merged, Child 0: 1 (as we want to replace the 0th child with it's parent, which is now a leaf)
- Node merged, Other Child: 0 (as we want to condense all 8 nodes into 1, and we don't want to double count this parent)
- Node Unchanged: 1 (as this node is still a leaf, and wants one spot in the output array).

These are populated during the `Split` and `Merge` phases.
After this, if we see there was a topology update, we do a scan on the `old_leaf_emits` array and combine this result with the array itself to determine with another kernel what should be placed in `active_leaf_new`.
- Case 1: emit value is 8. This means we should place, starting at that index in the scan, all 8 children indices of this node and set the `leaf_parents` to its own value. We update `leafIsFirstChild` for the first one to 1, and rest to 0.
- Case 2: emit value is 0. This means we don't include it in `active_leaf_new`, so we ignore it.
- Case 3: emit value is 1. This means we leave the node unchanged. We then make sure, if size is -1 indicating it was not a leaf (so it was merged), to get the parent by walking down the tree, update it, and update `leafIsFirstChild` accordingly if necessary.

Inside of this same kernel, we also construct the `new_potential_leaf_parents` based off of each case as well.
- Case 1: emit value is 8. This means we should add this previous leaf (new parent of 8 nodes) to this array, as it is now the parent of 8 leaves, and is only added once.
- Case 2: emit value is 1: In this case, to prevent double counts, we only add the parent to this array if it is the 0th child.

Another point to note is that, since this only needs to be recreated when we have a topology update, we use an atomicExc on a boolean flag in `Split` and `Merge` to determine if there was a topology update and, if so, we trigger the recreation scheme discussed above.

### Other Performance Optimizations

#### Warp Aggregated Task Reservations

This optimization follows the same idea for reducing atomicAdds described in the G-PICS Processing kernel section. This was applied to the filter list, refinement list, and shared work stack during partition and filter. For each, this requires many atomicAdds to common values/arrays between several threads at once, which causes contention.

In order to reduce this contention, we created a herlper which uses a warp ballot sync to identify which lanes have values to add, have only one thread in this warp do the atomic add to reserve space for all, and then transmit to other threads via shuffle sync and determine individual offsets via popc.

### Integration with G-PICS and Performance Results

In order to integrate this with G-PICS, we changed the network packet's snapshot to instead contain all our `active_leaves` array and associated boid ids from the partition, making sure these are placed sequentially as well.. This allows us to copy over only the information we absolutely need. 

For the actual G-PICS culling, we then just replaced the Uniform Grid in the kernels with the Active Leaves, allowing us to have better distributed work and reducing the number of super-dense or super-sparse cells.

The following are 3 graphs of the resulting performance of all 3 impementations (GLINT + GPICS, Uniform Grid + GPICS, and naive culling + Uniform Grid) at different camera counts:

![](images/20cam-cull.png)
![](images/100cam-cull.png)
![](images/1000cam-cull.png)

As we see here, although the pipeline is quicker at lower camera counts and lower boid counts with Uniform Grid + GPICS, as we extrapolate up our GLINT + GPICS ends up beating our Uniform Grid in performance.
This is due to the increased overhead GLINT has compared to the lightweight uniform grid, but as we extrapolate up the improved partitioning and boid density shown with the GLINT tree ends up more optimal.

### Limitations

#### Overflow

One limitation of this GLINT implementation is that each leaf has a set partition size. The bigger this is the more stoarge we are using, which hurts runtimem, so we tried to tune this to a number that is low but won't overflow. Currently, if we try to place more boids in a buffer than partition size, it is not handled (as it updates the size and does not place it in the buffer), so would likely cause illegal memory accesses as the simulation goes on.

The paper describes a method of overflow handling where it is placed in additional overflow buffers (common between all leaves) which is then checked if a specific leaf is full. However, as with well-tuned parameters this did not seem to be an issue, we did not implement this and focused on other areas of iprovement.

## Visualization

The CUDA Server includes an optional visualization mode for inspecting the simulation and spatial structures during development. It renders the boids simulation alongside indicator for virtual cameras, making it possible to see their positions and orientations updating in real time.

The viewer supports switching between local camera viewpoints and a seperate global camera that orbits the simulation. Local camera controls, for virtual cameras without an associated physical client phone, allows movement and rotation throughout the scene. For the virtual camera's associated with each phone, this allows for comparison between what the host thinks the local phones should see and what is actually visible on their screen, to verify the information matches up.
This is done with `G` to toggle between global and local view, and then `F` to switch between different local camera views in order.

For debugging the GLINT simulation, the viewer also supports displaying a wireframe that updates with the tree's topology in real time, allowing you to see the splits and merges as boids move around.
This is toggled with `H` when GLINT is enabled.

This visualization is implemented through a very simple OpenGL interop. The reason we went for this over a more modern API (such as Vulkan) is that this is not a core focus of the project and is there primarily as a means of debugging. The primary visual focus of this project was instead on the WebGPU client side, and the server's focus is the primary CUDA computations.

# WebGPU Client

## Design Goal

For the WebGPU side, the main idea is to reconstruct the boids selected by the host and render them from the phone's current viewpoint, with interpolation filling in the movement between network updates. The CUDA side already handles the simulation/culling described above, so the work here starts with the update and new boid arrays that arrive on the phone.

The design we went with separates this into 3 parts. [NetworkBoidState](webgpu%2Dclient/src/renderers/networkBoidState.ts) applies the packet to the decoder's state, [NetworkStage](webgpu%2Dclient/src/stage/networkStage.ts) keeps a completed copy available for rendering, and [NetworkBoidRenderer](webgpu%2Dclient/src/renderers/networkBoidRenderer.ts) draws that copy. This lets us keep the state being changed by an incoming packet separate from the state currently being shown (the positions, active flags, camera information, and interpolation timing all need to belong to the same completed update).

The overall flow is `receive packet -> validate / stage records -> decode on GPU -> check completion -> publish state -> interpolate / render`. The following sections go through what we store for these steps and how it changes as packets arrive.

## Decoder State and Buffers

To start, each client slot has a `NetworkBoidState` containing 2 vectors:

* `positionAndActive`: The first 3 floats store the position, and the fourth stores whether the slot is active. A value of zero means there is no fish in that slot, while one means it has a valid initialized position.
* `orientationQuat`: The 4 floats storing the fish's quaternion. A zero quaternion means we do not have a reliable heading yet, in which case rendering uses the fallback described in the orientation section.

This gives us 32 bytes per slot. The network layout is separate from the local simulation's position/velocity layout, so the network renderer reads the second vector as a cached rotation rather than as a velocity.

The relevant GPU buffers owned by `NetworkBoidState` are as follows, with the names in parentheses showing what the compute shader calls them:

* `previousStateBuffer` (`previousState`): The decoder state from before the current packet, which provides the earlier positions/orientations for interpolation.
* `nextStateBuffer` (`nextState`): The state being updated by the current packet.
* `newBoidMapBuffer` (`newBoidMap`): One flag per slot, recording whether that slot received an absolute initialization in this packet.
* `updatePacketBuffer` (`packedUpdates`): The current packet's update records after staging them into the GPU layout.
* `newPacketBuffer` (`packedNewBoids`): The staged absolute initialization records.
* `packetUniformBuffer` (`packet`): The record counts, capacity, sequence, and camera information associated with this packet.
* `decodeStatusBuffer` (`decodeStatus`): Whether the shader accepted every record in the packet.
* `decodeStatusReadback`: A separate buffer that receives the decoder status so the CPU can check it after submission.

There are also a few counts that we keep separate throughout the pipeline:

* `slotCapacity`: The maximum number of allocated client slots.
* `updateCount`: The number of update records in this packet, which also defines how far into the slot buffer this packet needs to go.
* `newCount`: The number of absolute initialization records. A new record's index in this array is separate from the destination slot stored inside it.
* `drawBound`: The accepted update prefix length that is later passed to rendering.

For example, we can allocate 20,000 slots while receiving a smaller prefix, and that prefix can still contain empty slots, so we keep capacity, prefix length, and active fish separate (allocating or requesting a slot does not mean it contains a visible fish).

The buffer ownership is in [NetworkBoidState](webgpu%2Dclient/src/renderers/networkBoidState.ts), with the shader bindings and state operations in [parse_packet_compute.wgsl](webgpu%2Dclient/src/shaders/parse_packet_compute.wgsl).

## Preparing and Validating a Packet

### Staging the Records

The network records keep the six byte format described in the CUDA section. For GPU access, we stage each record into 2 unsigned 32 bit words, which allows the shader to directly index an `array<vec2<u32>>` instead of reconstructing arbitrary byte addresses.

The CPU arrays used for this are:

* `updateUploadWords`: Reused storage for staging the update records.
* `newUploadWords`: Reused storage for staging the new boid records.
* `newDestinations`: A byte array used to remember which slots have already been claimed by a new record in this packet.

For each record, `stageGpuRecords()` puts the first 4 bytes into the first word and the remaining 2 bytes into the lower half of the second word. The upper half of that second word stores an index tag, formed from `GPU_RECORD_TAG_BIT` and the record's index.

This tag is checked again by `validNetworkRecordIdentity()` in the shader. For updates, the record index is also the slot being updated. For new records, it identifies the record being loaded, while the destination slot is read separately from that record (these do not have to be the same number).

Each staged record therefore takes eight bytes on the upload path, while the network still sends six bytes. The arrays are allocated once and reused, and the uploaded view only covers the records in the current packet. `pendingSequence` prevents another compute operation from reusing this storage while validation is still pending. The staging and checks are in [NetworkBoidState](webgpu%2Dclient/src/renderers/networkBoidState.ts) and [the packet shader](webgpu%2Dclient/src/shaders/parse_packet_compute.wgsl).

### Checking the Destinations

Before changing camera data or writing GPU buffers, `NetworkBoidState.compute()` checks the sequence, payload lengths, record counts, capacity, and camera values. The destination and free marker checks below use the staged data that will actually be uploaded, so those checks and the upload refer to the same record contents.

For the new boid destinations, we first clear `newDestinations`, then walk through the records in the following way:

1. Read the destination slot from the record and check that it is inside `updateCount`.
2. If `newDestinations[slot]` is already set, reject the packet because another new record has claimed that slot.
3. Otherwise, set that entry and check the update record at the same destination.
4. Require that update record to contain a free marker, so the update pass will clear the slot before the new boid pass initializes it.

This prevents 2 invocations from trying to initialize the same slot, and also makes the intended replacement order explicit (a new fish should not depend on whatever state happens to remain from the old occupant).

If a check fails, we reject the packet before applying it. The CPU does this validation/staging work, while reconstructing the actual world positions still happens on the GPU. The checks are in [NetworkBoidState.compute()](webgpu%2Dclient/src/renderers/networkBoidState.ts).

## Applying the Packet

After validation, we run `copyNextToPrevious`, `applyUpdates`, and `applyNewBoids` as 3 ordered compute passes. Each uses workgroups of 256 threads, with the first pass covering `slotCapacity`, the update pass covering `updateCount`, and the new boid pass covering `newCount`.

### Copying the Previous State

For each slot, `copyNextToPrevious` first copies its current `nextState` entry into `previousState`. This preserves the position/orientation that existed before applying the new packet.

After copying, if the slot is outside the incoming update prefix, we clear its current state and new flag. This is why the pass still covers the full capacity, since a smaller packet needs to remove the old tail as well.

### Updating Existing Slots

For each slot inside `updateCount`, `applyUpdates` first checks the staged record's index tag. If it does not match, the slot is cleared and the rejection is recorded.

For a valid record, we save the old `newBoidMap[slot]` into `wasNew`, then clear that map entry. Saving it first lets the orientation logic know whether this is the first update following an absolute initialization, while clearing it makes room for the new boid pass to record this packet's initializations.

The position update then considers the following cases:

* **Case 1: the record is a free marker.** Clear the current position/active flag, quaternion, and new flag, then stop processing that slot.
* **Case 2: the record contains a delta, but the slot is inactive.** Clear the slot and record a rejection. Even a zero delta cannot create an initialized position.
* **Case 3: the existing position or resulting position is invalid.** Clear the slot and record a rejection, since later deltas would otherwise keep using that invalid position.
* **Case 4: the slot is active and the position update is valid.** Add the decoded delta to the existing position and retain the active flag, then consider whether this delta should also change orientation.

`clearNetworkSlot()` only clears the current state and new flag, so the previous state remains available in its own buffer. Whether that previous entry can be used for interpolation is decided later using the active/new flags.

### Initializing New Slots

The last pass, `applyNewBoids`, works over the absolute initialization records. For each one, we read its destination, verify the record tag, and check that the destination is inside both capacity and the update prefix.

The next steps are:

1. Clear the destination's current state, so a failed replacement cannot keep an old occupant active.
2. Check the camera information attached to this packet.
3. Reconstruct the absolute position, checking any required direction and the resulting position along the way.
4. If reconstruction succeeds, write the position with an active flag of one and set `newBoidMap[slot]` to one.

This final step is the only operation that activates an empty slot. The quaternion remains unknown until we receive a useful movement sample, but the position is already valid and can be rendered immediately.

If reconstruction fails, the slot stays inactive and the shader records the error. A position at the world origin is still allowed when it was initialized correctly, so we do not use zero coordinates themselves to decide whether a fish is valid.

![](images/network_slot_lifecycle.png)

Keeping new initialization after the update pass allows clearing/replacing a slot in the same packet without the old update overwriting the new position. The 3 passes and their cases are implemented in [parse_packet_compute.wgsl](webgpu%2Dclient/src/shaders/parse_packet_compute.wgsl).

### Accepting the GPU Result

After submission, `decodeNetworkPacket()` waits for the GPU commands to finish and for `validateDecode()` to check the status. These are separate conditions, since a shader can finish running while rejecting some of the records.

The decoder checks the shader's acceptance result and any WebGPU errors before allowing the completed state to be published.

There are 2 main outcomes:

* No errors: Accept the decoded state and its `drawBound`, allowing the stage to publish it for rendering.
* An error occurred: Invalidate the session, so the following packets cannot continue from a position we no longer trust.

For a successful packet, only the acceptance result is read back to the CPU, while the boid state stays on the GPU. This completion handling is in [networkDecoder.ts](webgpu%2Dclient/src/renderers/networkDecoder.ts).

## Keeping a Completed State for Rendering

### Presentation Banks

![](images/network_presentation_banks.png)

Another issue we need to handle is that the decoder keeps updating its buffers as packets arrive, while rendering still needs positions, camera information, and interpolation timing that belong to the same completed update. The design we went with is to keep 2 separate presentation banks, where one holds the state currently available to rendering and the other is used to prepare the next state.

Here bank 0 is the published state and bank 1 is being prepared. After GPU completion and validation succeed, `published` switches to bank 1 and the next packet uses bank 0 (the roles alternate, without copying one bank into the other).

The relevant buffers and values are as follows:

* `bank.boids`: The bank's own copies of `previousState`, `nextState`, and `newBoidMap`. These have the same roles as the decoder buffers above, but belong to a completed packet used for rendering.
* `bank.camera`: The camera information associated with this bank's packet.
* `bank.interpolationBindGroup`: The binding for this bank's previous state and new boid map, along with the shared frame uniform.
* `published`: The completed bank currently available to rendering. This also stores its bank index, packet `sequence`, `drawBound`, and interpolation `timing`.
* `decodingSequence`: The packet currently being processed, which is set during decoding and cleared afterward.
* `packetStatus`: The stage's current state, used to decide whether rendering can access a completed generation or whether the stage has failed/been disposed.

For each packet, we first decide which bank to prepare. If no packet has been published yet, we use bank 0. Otherwise, we use the bank that is not currently referenced by `published` (so preparing the next packet does not replace the state the renderer is still using).

The next step is to decode the packet and copy its results into that selected bank. `NetworkPresentation.copyFrom()` adds copies for the previous state, current state, and new boid map after the compute passes in the same command encoder. Each copy is limited by `drawBound`, with 32 bytes per slot for each state buffer and 4 bytes per slot for the map.

After submission, there are 3 cases to consider:

* **Case 1: decoding is still pending.** Keep the current `published` state available. For the first packet, there is no published state yet, so there are no completed fish to draw.
* **Case 2: decoding and validation succeed.** Record the new completion timing and replace `published` with the selected bank's data. A zero `drawBound` produces a valid `empty` state; otherwise, the stage becomes `ready`.
* **Case 3: decoding fails or the stage has been disposed.** Do not publish the new bank. A decode failure marks the stage as failed, while disposal prevents a late completion from making an ended session available again.

While another packet is pending, we use `decodingSequence` to track it without replacing the previous `ready` / `empty` status. This is what lets rendering continue during that work, while a failed decode still stops the stage from being treated as usable.

At the start of a frame, `prepareFrame()` reads `published` once and uses that same state for all XR views. Encoding/submission then happen synchronously, so we do not hold onto a bank across an `await` while another packet could start reusing it. GPU queue order ensures that already submitted draws read the bank before later copies overwrite it.

The 2 banks' state/map buffers use 2,720,000 bytes at 20,000 slots, with the decoder, camera buffers, and frame uniform using additional space. The copies stay on the GPU and only cover the required prefix. Bank selection/publication are handled by [NetworkStage](webgpu%2Dclient/src/stage/networkStage.ts), with the copies in [NetworkPresentation](webgpu%2Dclient/src/renderers/networkPresentation.ts).

### Drawing the Required Slot Prefix

The published `drawBound` tells the renderer how far into the slot buffer it should read. For example, a bound of 12,000 requests slots 0 through 11,999, while slots above that range are excluded from the draw.

There can still be inactive entries inside this range, so the vertex shader checks `positionAndActive.w` before producing visible geometry. The presentation copies use the same bound, which keeps the draw from reading a tail that was not copied for this generation.

If the prefix shrinks, the decoder's full capacity maintenance clears the old tail. If it later grows, the presentation copy includes that larger prefix again before it is published. A zero bound is a valid empty update and requires no state/map copies.

This reduces work when the packet uses less than the full capacity, but the bound still describes requested slots rather than an exact visible fish count.

## Interpolating Between Updates

Since rendered frames and network updates happen at different rates, we use the previous/current positions to fill in the movement between completed packets. The timing values used by [NetworkInterpolation](webgpu%2Dclient/src/stage/networkInterpolation.ts) are:

* `completionTime`: When the latest accepted packet finished.
* `interval`: The time between the latest 2 successful packet completions.
* `factor`: How far the current frame has progressed through that interval, clamped between zero and one.

When a packet completes, we calculate the interval from the previous completion and store the new completion time. Each frame then divides the time since that completion by the interval to obtain its factor. If interpolation is disabled, timing is unavailable, or the interval is zero, the factor is one (which also lets the first packet display immediately).

In `interpolateNetworkBoid()`, the cases are handled in this order:

* **Case 1: the current slot is inactive.** Return the inactive current state, which the renderer excludes.
* **Case 2: the factor is one.** Use the current position/orientation directly.
* **Case 3: the previous slot was inactive.** Use the current state, since there is no previous fish to interpolate from.
* **Case 4: `newBoidMap[slot]` is set.** Use the initialized current state, since the previous entry may belong to a different occupant.
* **Case 5: the slot remained active and was not replaced.** Blend previous/current positions using the factor and interpolate their orientations.

Cases 3 and 4 are what keep a new fish from travelling along a path that the simulation never produced. Its slot can have an old position in the previous buffer, but that does not mean the position belongs to the fish now occupying it.

For orientation, equivalent quaternion signs are aligned before blending, and the result is normalized afterward. An unknown quaternion is handled separately by the orientation helper, so it does not discard otherwise useful position history.

Once the factor reaches one, we hold the received position instead of predicting additional movement. This adds some presentation delay and a late packet can still cause a pause, but it keeps the interpolation based on completed states and local timing. Interpolation can be disabled with the `interpolate=0` page parameter, and the shader logic is in [network_interpolation.wgsl](webgpu%2Dclient/src/shaders/network_interpolation.wgsl).

## Updating the Fish Orientation

The position stream does not include a full mesh rotation, so we derive a heading from useful position changes and store the result in `orientationQuat`. This lets us update the rotation once per useful boid update and reuse it for all vertices, which avoids rebuilding the same coordinate frame repeatedly while rendering the mesh.

However, not every position correction is a useful direction measurement. The values used to decide this are:

* `wasNew`: The saved new flag from the preceding packet, indicating that this is the first update after absolute initialization.
* `atRail`: Whether any delta component is at an endpoint of the signed 16 bit range.
* `deadband`: The small movement threshold, calculated from `NETWORK_HEADING_DEADBAND_STEPS` and the position delta scale.
* `orientationQuat`: The current cached rotation, or an unknown rotation if a useful heading has not been established yet.

The position update is applied first. After that, we keep the existing orientation if `wasNew` is set, if `atRail` is true, or if the delta's squared length does not exceed the squared deadband. This means an initialization correction or a very small quantized movement can still move the fish to the correct position without also turning it.

If the sample passes those checks, `transportNetworkOrientation()` handles 2 cases:

* **Unknown orientation:** Align the model's local +Z forward axis with movement, then use world +Z as the scene up direction to establish its dorsal direction. If those directions are nearly parallel, use a fallback axis so the calculation does not depend on an almost zero cross product.
* **Existing orientation:** Rotate the previous forward direction toward the new heading using a shortest swing, with the previous rotation as the starting point so the roll stays continuous. A near reversal is handled through the previous body side axis in 2 swings, then the result is normalized and its sign aligned with the previous quaternion.

Until there is a reliable heading, `networkRenderOrientation()` supplies a deterministic fallback for drawing. This only rotates the mesh around its current center, and does not write a new position or artificial movement into the decoder state.

The heading checks are in [applyUpdates()](webgpu%2Dclient/src/shaders/parse_packet_compute.wgsl), with construction/transport/interpolation in [network_orientation.wgsl](webgpu%2Dclient/src/shaders/network_orientation.wgsl).

## Rendering the Fish Meshes

### Preparing Shared Geometry

For the assets, we prepare indexed geometry ahead of time containing positions, normals, and vertex colors. Preparation applies the source transforms, centers each mesh, and gives the fish the same local convention, with +Z toward the nose and +Y toward the dorsal side.

This makes the orientation and swimming code reusable across species. Each mesh is normalized to 2.6 model units in length, then the geometry scale of 0.25 is applied once while rendering, giving 0.65 simulation units before XR conversion (the size of the mesh and the physical scale of the simulation remain separate settings).

The static vertices/indices are uploaded once and shared between instances, while each instance reads its position/active flag and quaternion from the completed presentation state. Material colors are included in the vertices, so differently colored parts can share a draw without separate material draws for every part.

The live shader currently uses those colors without lighting, although normals remain part of the vertex layout.

Color handling also depends on the attachment format. For `rgba8unorm` / `bgra8unorm`, we convert the prepared linear colors into display encoded colors during upload. Attachments that perform their own sRGB conversion and floating point XR targets receive linear colors, so the unlit path avoids repeating this conversion for each vertex or fragment.

The setup is in [NetworkBoidGeometry](webgpu%2Dclient/src/renderers/networkBoidGeometry.ts) and [NetworkBoidRenderer](webgpu%2Dclient/src/renderers/networkBoidRenderer.ts), with the source/adaptation details in the [asset attribution](webgpu%2Dclient/src/assets/clown/ATTRIBUTION.md).

### Geometry Quality

The prepared quality levels are `reference`, `welded`, `medium`, and `low`. Reference keeps the prepared source geometry, while welding shares vertices with identical positions/colors. For Dory, this reduces 1,400 vertices to 464 while keeping all 702 triangles.

Medium and low additionally simplify triangles offline, with Dory using 198 and 118 triangles respectively. The other species have different budgets because their important features do not simplify equally well (the Brown Fish's red fin and the Clown Fish's stripe boundaries needed more conservative handling).

Each level retains the same pivot, bounds, and scale, so selecting another level does not intentionally move or resize the fish. [fishGeometry.ts](webgpu%2Dclient/src/assets/fishGeometry.ts) captures the `meshLod` setting when the page loads, using `welded` by default. This remains a fixed choice for the session, while automatic switching based on distance is separate work. The preparation settings are recorded with the [asset tools](webgpu%2Dclient/tools/fish%2Dpack/README.md).

### Drawing Multiple Species

For the mixed renderer, we assign species using the original client slot modulo 4:

* Remainder 0: Dory, using slots 0, 4, 8, and so on.
* Remainder 1: Brown Fish, using slots 1, 5, 9, and so on.
* Remainder 2: Clown Fish, using slots 2, 6, 10, and so on.
* Remainder 3: Tuna, using slots 3, 7, 11, and so on.

This lets each species draw read every fourth state from the same buffer, instead of copying the boids into separate species lists every frame. The relevant values in `NetworkBoidRenderer` are:

* `meshes`: The prepared geometry/pipeline entries, one for each species.
* `slotStep`: The distance between slots used by one draw, which is 4 for the mixed renderer and 1 for the single geometry path.
* `slotOffset`: The species remainder, from 0 through 3.
* `count`: The completed `drawBound` passed into `drawBoids()`.
* `instances`: How many slots this species has inside that prefix.

For each species, we first check whether `slotOffset` is already outside `count`. If it is, we skip that species before binding its buffer offset. Otherwise, we subtract the offset from the prefix length, divide by `slotStep`, and round up to get `instances`.

The draw binds the state buffer at 32 bytes times `slotOffset`, with an instance stride of 32 bytes times `slotStep`. For 4 species, that is a 128 byte stride, and each draw uses its own mesh's actual index count.

Inside the vertex shader, `instance_index` starts at zero for each draw. We multiply it by `NETWORK_SLOT_STEP` and add `NETWORK_SLOT_OFFSET` to recover the original packet slot, then use that slot for previous state, the new boid map, and swimming phase.

All 4 draws together cover the requested prefix once, including its inactive holes, so the instance work is not multiplied by 4. Species remains stable while a client slot is retained, but a later slot assignment or another phone can display the same simulated boid differently because the packet does not carry a global species identity.

The draws are in [NetworkBoidRenderer](webgpu%2Dclient/src/renderers/networkBoidRenderer.ts), with the slot mapping in [network_boid_render.wgsl](webgpu%2Dclient/src/shaders/network_boid_render.wgsl).

### Procedural Swimming

![](images/fish-movement.gif)

The meshes are prepared as static geometry, so swimming adds a small sideways travelling wave in local space. We keep its clock separate from packet completion, since otherwise the tail motion would depend on when network updates happened to arrive.

The existing 16 byte frame uniform is used as follows:

* `interpolation.x`: The position/orientation interpolation factor.
* `interpolation.y`: The current bounded swimming phase.
* `interpolation.z`: The applied amplitude, set to zero when swimming is disabled.
* `interpolation.w`: Reserved, kept at zero.

`swimmingOrigin` is set during the first frame uniform update. For following frames, `networkSwimmingPhase()` computes elapsed time and reduces it to a phase within one cycle before uploading it, so packet completion and reaching the interpolation endpoint do not reset the animation. All views/species in one frame use this same clock sample.

For each vertex, the shader handles the following cases:

1. The fish is inactive: Exclude it before deformation.
2. Amplitude is zero: Keep the original local position.
3. The vertex is at or ahead of `NETWORK_SWIM_START_Z`: Keep its original position, which leaves the head fixed.
4. Otherwise: Calculate a clamped tail factor `u`, combine frame phase with progression along the body and a phase derived from the original slot, then offset local X by the resulting wave.

The displacement grows with `u` squared, so movement increases toward the tail. Using the original slot for the individual phase keeps the fish from all swimming in synchrony without storing another animation value for every fish.

After deformation, we apply the geometry scale, quaternion rotation, world translation, and camera projection in that order. Swimming changes the displayed mesh without changing the decoded positions or presentation buffers, and it adds vertex shader work without another compute pass or network message.

The live page enables swimming by default, and `swim=0` disables it. Timing is handled by [networkSwimming.ts](webgpu%2Dclient/src/stage/networkSwimming.ts) and [NetworkInterpolation](webgpu%2Dclient/src/stage/networkInterpolation.ts), with deformation in [network_swimming.wgsl](webgpu%2Dclient/src/shaders/network_swimming.wgsl).

## AR Integration (WebXR)

In order to add the AR integration, we went with the WebXR library. This supports an experimental WebXR/WebGPU binding and allows us to start an immersive AR session for Android Chrome.
This brings us to our decision to drop IOS support and only create this project for Android devices. In order to keep this as an easily-accessible web app in WebGPU and not require a dedicated app to run, we woul need proper position/rotation tracking via the web. However, IOS blocks this with all major web browsers (safari, chrome, etc).
With Android, we are able to get WebXR (a powerful library for AR development) to get 6 degrees of freedom tracking on major web browsers (i.e. chrome) and integrate directly with WebGPU, so we went ahead with this for our implementation.

### 6 Degrees of Freedom Tracking

Firstly, we integrated 6 Degrees of Freedom tracking (extremely precise relative position tracking in 3D space). 
To do this, we first request a local reference space from WebXR and obtain.an initial view Pose.
We then establish and offset reference opse from that initial poose, so subsequent positions and orientations are relative to that starting pose.

Each XR frame, we then setup a callback to read translation and quaternion orientation data from WebXR (in meters), convert that to simulation units (configurable parameter).
After this, we can update our current position pose from this and run our rendering pipeline.

One limitation we have here is that we have no way to determine relative positions to the other phones in the simulation. Currently, we just have each phone start at the origin (0,0,0), and then make sure to start them in the same place. 
In order to have proper position initialization, this would require setting up 2 physical points in the real world and then doing calibration with respect to those and the internal gravity sensor. However due to time limitations and physical requirements for this, we did not end up implementing this approach and is left as a future possible extension.

### Integration with CUDA Host

On the CUDA Server, we have several virtuall cameras, and associate one with this phone upon connection. This is what we do all the culling and packet creation algorithms with respect to so, in order to make sure this is all up to date, we also make sure to send our absolute position and orientation data back to the Host via the existing websockets. 
When the CUDA Server receives this, it can then update the position/rotation of the corresponding virtual camera and run the rest of the pipeline as normal.

### Camera Integration 

![](images/webxr-simulation-pipeline.png)

In order to render the camera behind our simulation, we had to use the experimental WebXR/WebGPU integration. After this, we changed the rendering pipeline to no longer start with the WebGPU side, and instead be controlled by the WebXR side.
This required making sure they have a common references like Device and Renderers. This is initialized with WebXR, and then instead of calling our WebGPU animate every frame, we call the WebXR's.

The new pipeline calculates the latest XR Pose as mentioned in the 6DOF section, render the Camera in the background, render the water overlay ontop, and then call our existing Boids renderer to put the actual simulation in the front.

## Water Overlay

![](images/full-client.gif)

### Limitations

Before getting into the overlay itself, it is worth noting one major limitation we had with this immplementation. 
Since the WebGPU binding is still experimental, we are unable to access the actual Camera data as a buffer each frame. We are able to render it behind everything but, as it is only made to support WebGL right now, we cannot do any post processing on the camera data itself.

This also prevents us from getting depth information, so we are unable to make proper caustics on the water floor or depth fog on the environment as we original wanted to.

### Water Color Overlay

The first feature we implemented is a basic blue-green tint to the overall render to mimic water. This is done via a full screen semi transparent rectangle.
In order to make it more realistic, we created a deep and surface water color as well, and then mixed between them as the camera looks up or down, so looking at the floor appears darker than looking straight up. This direction is made sure to be gravity-aligned as well and not based on initial orientation.

### Vignette

The next feature we implemented is Vignette. This adds a peripheral dimming by taking the distance from the screen center to each fragment, and then increasing opacity of the water overlay.
This is a screen-space effect and not done in 3D space due to limitations mentioned above.

### God Rays

![](images/god-rays.gif)

Another feature we added is God Rays. These work by first layering one-dimensional noise to create broad and narrow light rays.

Then, we use the current time to animate the pattern, and integrate it in with camera movement/rotation so it appears to be constant in 3D space.

We also added strength variability, so depending on looking direction the ray appears stronger or weaker.

### Worley Caustics

![](images/caustics.gif)

The final feature we implemented is adding caustics ontop of the water overlay. Due to limitations we were unable to render this ontop of the floor/other surfaces, so this is a screen-space 2D implementation.

This is implemented via Worley noise as a backing, which splits up the view into several grid cells, creates a random point in each cell via noise functions, and then changes the render based on distance to nearest point.

FOr this implementation, we also look at the second nearest point, and use the difference between the 2 to estimate bright cell boundaries (so the greater the distance, the brighter the caustic).
Next, we added animated feature points, so over time we shift our noise function slightly via sin waves to have the noise move over time. We also added a basic domain warping over the moving caustics so it does not have hard lines.

Lastly, we added an aspect-ratio correction to adjust the pattern for each user's phone screen to prevent weird looking noise on taller or wider phones.

# Networking

## Design Goal

For the networking side, the main thing we need is to move the CUDA server's results onto each phone while keeping track of how far that phone has actually processed them. Since most updates contain changes to an existing position, we also need to keep those updates in order (receiving a later packet is only useful if the state it builds on is already correct).

The CUDA section describes how the update/new boid arrays are created, so this section starts when those arrays are ready to be sent. The overall flow is `CUDA packet buffers -> host queue -> socket queue -> client decoding -> completed state -> ACK`, with separate state for each step so we can tell the difference between producing a packet, sending it, and finishing it on the phone.

## Connecting the Host and Browser

The current transport uses Boost.Beast / Boost.Asio on the C++ host and the browser's WebSocket API on the phone. Reads/writes run asynchronously on the network event loop, which allows the packet creation thread to hand off its results while socket communication continues separately.

For deployment, Caddy serves the built page over HTTPS and forwards the secure WebSocket endpoint to the C++ listener on loopback. This gives the page/socket a matching secure origin while keeping the host listener local to the machine (the phone still needs to trust the certificate used by that endpoint). The transport is in [webSocketServer.cpp](CUDA%2Dserver/src/network/webSocketServer.cpp), with the forwarding configuration in [Caddyfile](deploy/Caddyfile).

## Moving Packets Between the Host and Socket Queues

Another detail we need to account for is that the CUDA packet buffers are reused, while a socket write can continue after the sending function returns. The design we went with is to copy each completed packet into an owning message first, then move that message through the queues until the socket finishes using it.

The relevant state is as follows:

* `pending`: One `PendingPacket` entry for each configured phone, containing its host queue, counters, and whether that stream is still active.
* `messages`: The queue inside each `PendingPacket`, holding serialized messages that still need to be handed to the socket.
* `scheduled`: Whether a call to `drain()` has already been scheduled for this camera, which prevents every packet arrival from posting another drain for the same pending work.
* `outgoingMessages`: The socket session's own queue. Its front message stays in memory while the asynchronous write reads it.

First, `serializeNetworkPacket()` copies the header/payloads into a `std::vector<std::byte>`. `enqueue()` then moves that vector into the camera's `messages` queue and schedules `drain()` if needed. The queue and counters are protected by `pendingLock`, since the packet producer and network event loop can access them from different threads.

When `drain()` runs, it swaps the pending messages into a local queue while holding the lock, then releases the lock before handing those messages to the transport. This lets the producer keep adding later packets without holding the lock for the whole socket handoff.

The socket handles its own queue in the following way:

1. If `outgoingMessages` was empty, adding a message also starts `writeNext()`.
2. If a write is already in progress, the new message waits behind the current front entry.
3. After a successful write, the callback removes the front entry and starts the next one if the queue is still nonempty.
4. If the write fails, the connection is closed instead of continuing with the remaining messages.

The important part is that the front vector is only removed after the write callback runs, so its bytes remain valid for as long as the socket needs them. Once serialization has made that owning copy, the packet worker can release the reusable CUDA host buffers, even though the socket write and phone's ACK may happen later. This extends the synchronization described in the CUDA section without making the packet worker wait for the phone to finish decoding. The implementation is in [networkHost.cpp](CUDA%2Dserver/src/network/networkHost.cpp) and [webSocketServer.cpp](CUDA%2Dserver/src/network/webSocketServer.cpp).

## Packaging One Complete Update

Each simulation update is sent as one binary message, consisting of a 92 byte header followed by the update payload and new boid payload. The header stores the following information:

* `sequence`: Which simulation packet this is within the session.
* Update payload length: The number of bytes taken by the update array.
* New boid payload length: The number of bytes taken by the initialization array.
* `camera.position`: The position of the camera associated with this packet.
* `camera.inverseProjView`: The matrix used to reconstruct positions encoded relative to that camera.
* `camera.maxDepth`: The depth scale required by the new boid records.

These are written in that order using explicit little endian values, then both payloads are appended. Keeping them together means the decoder receives the update array, initialization array, and camera information from the same packet (a phone moving after the packet was created should not change how its encoded positions are interpreted).

On receipt, the browser checks the total message length, record alignment, and assigned slot capacity before passing anything to the decoder. It exposes the two payloads as views into the received `ArrayBuffer`, so separating them does not require another copy, although the GPU staging described earlier still does. This framing is implemented in [packetWire.cpp](CUDA%2Dserver/src/network/packetWire.cpp) and [packetWire.ts](webgpu%2Dclient/src/network/packetWire.ts).

## Session Startup

A connected socket does not immediately mean the phone can process packet zero, since it may still be creating the GPU buffers and rendering pipelines. Because of this, we keep a startup state for each participant and only begin the stream after all assigned phones have finished that initialization.

The host's relevant session state is:

* `participants`: The configured set of phone entries, with the array index also identifying the assigned camera.
* `clientId`: The connection currently occupying a participant entry.
* `ready`: Whether that participant has completed initialization and sent `READY`.
* `phase`: Whether the session is `Collecting`, `Starting`, `Streaming`, or `Failed`.

During `Collecting`, a new connection receives a free participant entry and an assignment containing its camera index, slot capacity, and expected participant count. The client then creates its decoder/state/rendering resources through `onAssignment()`, waits for that work to finish, and sends `READY` if the connection is still open.

The host's `allReady()` checks that every participant has both a `clientId` and a set `ready` flag. Once this is true, `tryStart()` enters `Starting`, queues `START` for each participant, and changes to `Streaming` only after those sends are accepted and the participants are still present.

The other cases are handled as follows:

* A participant leaves during collection: Clear its entry so another connection can take that assignment.
* A connection arrives after collection has ended: Reject it, since it does not have the starting state of the running stream.
* Sending `START` fails: Enter `Failed` and disconnect the participants instead of allowing only part of the group to start.
* Client initialization finishes after its connection closes: Stop without sending a late `READY`.

This barrier covers application/GPU preparation, while acquiring the first tracked XR pose remains a separate step. A failed running stream needs a fresh session, since we do not currently rebuild its previous slot history on reconnect. These rules are in [networkSession.cpp](CUDA%2Dserver/src/network/networkSession.cpp) and [NetworkClient](webgpu%2Dclient/src/network/networkClient.ts).

## Processing Packets and Sending ACKs

After `START`, the browser queues simulation messages and processes them one at a time. The state used by [NetworkClient.processMessages()](webgpu%2Dclient/src/network/networkClient.ts) is as follows:

* `messages`: Received simulation messages waiting to be decoded.
* `processing`: Whether the processing loop is already running, so receiving another packet does not start a second loop.
* `nextSequence`: The next sequence that can be accepted, initially zero.

For each queued message, the client first parses it and compares its sequence with `nextSequence`. If they differ, it fails the session instead of skipping ahead (later deltas would otherwise start from a position that is missing an earlier update).

If the sequence matches, the client calls `onPacket()` and waits for decoding, initialization validation, and publication of the completed state described in the WebGPU section. It then checks that the connection is still open, sends the ACK, and increments `nextSequence` before processing the next message.

There are therefore two main completion cases. If processing succeeds and the connection remains open, we acknowledge that packet and continue. If decoding fails or the connection closes during that work, we do not send an ACK afterward. An ACK means the update has become usable client state, while actually displaying it still depends on the separate render loop.

## Tracking Progress and Limiting Pending Work

On the host, we keep three counters inside each `PendingPacket`:

* `submitted`: How many simulation packets have been accepted into the host handoff queue.
* `sent`: How many have been accepted by the socket layer (this does not mean the asynchronous write has completed).
* `acknowledged`: How many updates the client has successfully processed and acknowledged.

The number still outstanding is `submitted` minus `acknowledged`. Since sequences start at zero, `submitted` also identifies the next packet sequence the host expects from the producer, and `acknowledged` identifies the next ACK sequence it can accept.

For an incoming producer packet, `enqueue()` considers these cases:

1. The camera is inactive or the session is not streaming: Do not accept another packet for that stream.
2. Its sequence differs from `submitted`: Reject the packet and stop the affected stream.
3. Eight packets are already outstanding: Reject the additional packet and stop the affected stream.
4. Otherwise: Add the message to the queue, increment `submitted`, and schedule the handoff if needed.

Eight outstanding packets are permitted, so the failure happens when another packet would exceed that window. The browser also checks `messages.length` plus one when `processing` is true, which includes the packet removed from the queue but still being decoded.

For an ACK, the host checks that the stream is active, the sequence equals `acknowledged`, and `acknowledged` is still below `sent`. If all three hold, it increments `acknowledged`; otherwise it rejects the ACK. This prevents duplicated/future ACKs from making the queue appear emptier than it really is.

A larger window gives us more room for a temporary slowdown, but it does not increase the phone's sustained processing rate. We also cannot discard a queued delta and continue with the next one, since the next one still depends on the missing change. The current implementation therefore stops an overloaded stream, while adaptive throttling and automatic snapshot recovery remain separate work.

The target packet rate is 20 updates per second, which is separate from render FPS. A phone can draw several interpolated frames from one completed update, and rendering can also delay packet work on the same GPU queue, so the target send interval alone does not tell us whether the phone is keeping up. The limits/counters are in [networkHost.cpp](CUDA%2Dserver/src/network/networkHost.cpp) and [networkClient.ts](webgpu%2Dclient/src/network/networkClient.ts), with pacing in [config.h](CUDA%2Dserver/src/config.h).

## Handling a Position Change That Does Not Fit

One additional case in packet creation is a position change that cannot fit in the delta representation. Boundary wrapping can produce this, since crossing the edge by a small distance places the boid at a very different coordinate on the opposite side.

Before writing a delta, `tryQuantizeNetworkDelta()` divides each component by `networkPositionDeltaScale`, rounds it, and checks that it fits a signed 16 bit value. The packet kernel then handles two cases:

* All components fit: Write the delta, update the host's reconstructed client position, and refresh that slot's epoch to `currentEpoch`.
* A component does not fit: Set the boid's new initialization flag and return without refreshing the old slot's epoch.

The existing cleanup then sees that the old slot was not retained for this epoch and releases it, while the new boid path makes the boid eligible for another absolute initialization. This uses the slot allocation described in the CUDA section, and the client's new slot rules ensure the replacement starts at its initialized position without interpolating from the old occupant.

This changes how the large movement is transmitted without changing the simulation's wrap behavior. The check and its caller are in [network.cu](CUDA%2Dserver/src/packet_creation/network.cu).

## Camera Feedback and Participant Allocation

While XR tracking is valid, the client sends its absolute position/quaternion at a target interval of 50 milliseconds. The host checks the values, normalizes a usable quaternion, and stores the newest pose in `cameraPoses[cameraIndex]`.

The simulation thread calls `consumeCameraPose()` to copy out that pose and clear the pending entry. If several poses arrive first, the newest replaces the older pending value, which works because each message gives a complete pose (the boid deltas cannot use this same replacement rule). The encoding/handoff are in [sessionWire.ts](webgpu%2Dclient/src/network/sessionWire.ts) and [networkHost.cpp](CUDA%2Dserver/src/network/networkHost.cpp).

We also size live packet resources from the session's configured participant count. This determines the sending workers, semaphores, slot state, packet buffers, and relevant packet processing dimensions, so a host with a hundred virtual cameras does not create a hundred live streams when the session only expects one phone. This count is chosen for the session rather than resized after every connection change, through [main.cpp](CUDA%2Dserver/src/main.cpp) and [network.cu](CUDA%2Dserver/src/packet_creation/network.cu).


# Credits

- **G-PICS:** Nouri, Z., & Tu, Y.-C. (2018).
  [GPU-Based Parallel Indexing for Concurrent Spatial Query Processing](https://doi.org/10.1145/3221269.3221296).
  ACM SSDBM 2018.

- **GLINT:** Teng, D., Nehe, A., Emanuel, P., Baig, F., Kong, J., & Wang, F. (2021).
  [GPU-Based Real-time Contact Tracing at Scale](https://doi.org/10.1145/3474717.3483627).
  ACM SIGSPATIAL 2021.