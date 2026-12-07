DistrubOcean 
============

**University of Pennsylvania, CIS 5650: GPU Programming and Architecture Final Project**

 Veer Kakar
  * [LinkedIn](www.linkedin.com/in/VeerKakar), [personal website](https://veerkakar17.github.io/PortfolioWebsite)
* Tested on: Linux Fedora 44 (Dual Boot from Windows 11 Laptop), Intel Ultra 9 275HX, NVIDIA 5070 laptop

<add your guys's stuff here>

<preview gifs>

# Overview

## Project Goal
This project is focused on making a general system that allows multiple users to **view** and **interact** with the same large scale simulation in an **efficient** manner. This is attempting to solve a general problem that can be applied to many different AR/VR/Multiplayer game settings. In specific, this is focusing on giving access to a common complex, large-data system  via multiple lower-end systems that couldn't handle simulating the whole thing Peer to Peer amongst themselves.

For this specific implementation, we focused on a common simplistic simulation algorithm called the **Boids Flocking** simulation. This is described in the next section in more detail, but was chosen as it's a simple simulation with an easy to generalize concept, that still results in expensive computation when scaled up. 

## Background: Boids Simulation

<basic boids GIF here>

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

<ASDF FINISH>

### Configuration Options
<ASDF FINISH>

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

![](compressed-boid-records.png)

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
![](packet-size-chart.png)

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

By doing this, we were able to greatly speed up the overall performance by <ASDF PERFORMANCE ANALYSIS HERE>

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
![](culling-warp-optimized.png)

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

![](20cam-cull.png)
![](100cam-cull.png)
![](1000cam-cull.png)

As we see here, although the pipeline is quicker at lower camera counts and lower boid counts with Uniform Grid + GPICS, as we extrapolate up our GLINT + GPICS ends up much quicker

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

Another feature we added is God Rays. These work by first layering one-dimensional noise to create broad and narrow light rays.

Then, we use the current time to animate the pattern, and integrate it in with camera movement/rotation so it appears to be constant in 3D space.

We also added strength variability, so depending on looking direction the ray appears stronger or weaker.

### Worley Caustics

The final feature we implemented is adding caustics ontop of the water overlay. Due to limitations we were unable to render this ontop of the floor/other surfaces, so this is a screen-space 2D implementation.

This is implemented via Worley noise as a backing, which splits up the view into several grid cells, creates a random point in each cell via noise functions, and then changes the render based on distance to nearest point.

FOr this implementation, we also look at the second nearest point, and use the difference between the 2 to estimate bright cell boundaries (so the greater the distance, the brighter the caustic).
Next, we added animated feature points, so over time we shift our noise function slightly via sin waves to have the noise move over time. We also added a basic domain warping over the moving caustics so it does not have hard lines.

Lastly, we added an aspect-ratio correction to adjust the pattern for each user's phone screen to prevent weird looking noise on taller or wider phones.

# Networking

# Credits

