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

## Feasibility Probe
One issue that came up with this idea originally was that, relative to everything else, networking is very slow, and modern phones are extremely powerful. Due to this, there may never be a case where the CUDA side becomes a bottleneck, and the networking will always stop us. In order to investigate if this is true and our project has a use case, we did some benchmarking.

<finish with full information>

# CUDA Server

## Overall Pipeline


## Network Packet Creation

### Compressed Format

### Pipeline

### Initial Performance Optimizations

## Optimized Multi-Camera Culling (G-PICS)

### What is G-PICS?

GPU-Based Parallel Indexing for Concurrent Spatial Query Processing (G-PICS) is a paper for optimizing processing of multiple concurrent spatial queries. In this context, a spatial query is asking how many objects (particles/boids in this case) overlap with a specific region (visible by a camera in this case). 
For the rest of the GPICS section, we will be referring to camera visibility. For our implementation, we are applying this paper to optimizing culling of a large particle simulation for multiple virtual cameras concurrently.

To start, the naive implementation was to do a kernel over all boids, and then check for each which cameras they overlap with, and atomicAdd themselves to that respective list. 
For G-PICS, we split this into 2 different kernels, with the flow represented by the diagram here from the paper:

<ASDF put diagram here>

The first kernel determines which cameras can see each grid cell, and then the second kernel uses this information to create the actual output lists. We will go more into detail on both of these in the following 2 sections.

#### First Kernel

To start, it's important to note what we consider a "cell". For the initial implementation, we use the original boid coherent grid cells, and for the second implementation we use leaves of a special Octree described in the GLINT section.

This kernel parallelizes over each grid cell, and then checks for each camera whether any part of it overlaps with the view. If so, it atomicOrs into a visibility bitmap (where visibility from camera i is represented by the ith bit as 1). This was used instead of a standard atomicAdd survivor list as it reduced contention and improved performance.

#### Second Kernel

This second kernel launched with one block per each grid cell, and then one thread per camera. This allows the positions of each boid in this cell to be loaded into shared memory, and then atomicAdd's boids to each camera's output list if visible. 

This was followed directly from the paper, but after comparing with the naive method this ended up being much less efficient (shown in the performance comparisons section). To do this, I used 2 main performance optimizations highlighted below.

##### Warp per query
The first optimization was optimal due to our camera count being much less than our boid count for this simulation. This means that we often would have more threads in a block than cameras overlapping with this cell.

However, this brings up 2 additional complications: we may have less warps per block than cameras overlapping in some cases, and we can't allocate shared memory equal to number of boids noting each cell has a variable amount. Due to this, the overall flow ended up as mentioned below.

We first have every thread/warp cooperate on loading boid positions into shared memory. To account for the variable amounts, we use a set tile size, where we load at least that amount and consider the rest of the algorithm on the first tile_size boids. We then do this for each tile_size boids until we have considered all boids in this cell (and synchronize before/after loading each time).

For each tile size, we then have each warp cooperate on this tile's boidis on a single camera. After finishing, they step over warpsPerBlock cameras to traverse the next without needing synchronization. For each one, we use a similar method where each thread considers a singular boid (starting with their index in the warp), and then step over threadsPerWarp boids each time.

After this, for each boid that is within each camera's range is atomicAdd'd to the output survivor list.

##### Reducing AtomicAdds

The second optimization is regarding the final atomicAdd in the second kernel. Since this was found after profiling to be a major point of contention, as every thread in each warp would try to access this potentially at the same time, we did some additional syncs to try and optimize this.

To do this after determining survivors, instead of directly adding, we do a ballot sync over the warp to get a mask of which thread has a boid to add. Then we have only the 0th thread in a warp to atomicAdd that many slots to the end of the survivor array. This will then only get contended by one warp per each block, as opposed to every thread in one warp of each block.

After this atomic add, we use a shuffle sync to share the first free index allocated in the survivor array with all threads in this warp, and use popc to give the ith surviving thread their offset to place their boid's index.

The reason we decided to do the tile creation loop first and then the warps walking over cameras is to allow every thread to collaborate on populating the shared memory, even if they don't have work to do in this iteration of the loop.

## Optimized Dynamic Updating Octree (GLINT)

### Why GLINT over G-PICS Tree?

While the previous section described the G-PICS culling algorithm, the second half of that paper described, instead of using our default Boids Uniform Grid, creating a special Octree optimized for spatial locality of leaves. While this would make culling more efficient, the drawback they highlight is that updating the topology is much more inefficient. In a simulation like Boids where particles are constantly moving and shifting around very fast, this would be an issue.
To counter this, I decided to use a different tree from a paper called GLINT, which optimizes for efficient topology updates and updates between nearby neighbors without rebuilding the whole tree each time.

### What is GLINT

GLINT is a paper describing a 2D Quadtree implementation for contact tracing. The high level idea is to have each person walk down the tree each frame, and place themselves in the corresponding leaf. While doing this, we keep track of what the parent of this leaf corresponding to each person is, so we can use this to determine which leaves contain people that may have come into contact with each person.
After doing this, we can further process the person-parent pairs to determine which leaves are within this person's contact distance. Once this is determined, a final processing step looks at each person-leaf pair, compares them with every other person in that leaf, and updates contact information if necessary. The exact contact tracing portion and how this is detected/maintained will be omitted in this explanation as it is not relevant to our usecase of htis paper.

After doing all the updates, GLINT then handling the dynamic resizing. The idea is to check all current leaves and check if any are greater than a certain density threshold. If it is, then we split the leaf into 8 children. After this we do another pass over all parents of leaves, and determine if the sum of people in all children are smaller than a threshold, and then merges all 8 children into one node. 
This topology update is then applied for next frame when the people once again partition themselves by walking down this tree.

### Tree Representation in Memory

The following is a diagram from the GLINT paper showing the representation in memory:

There are 4 main buffers stored on the GPU.
- `node_lst`: Pre-Allocated list of Tree nodes. Each one stores child indices (if not a leaf), partition_idx and size (if leaf), and min/max coords
- `node_stk`: Paired with head and tail pointers giving list of currently unallocated nodes from `node_lst`. Popping and pushing nodes from this stack is done via atomic operations on the head/tail pointers to reserve/free space, and then reading/updating the values there.
- `part_lst`: Pre-Allocated list of partition buffers. Each one consists of an array of Boid indices that are inside of this leaf. 
- `part_stk`: Paired with head and tail pointers giving list of currently unallocated partitions from `part_lst`. Popping and pushing semantics mimic `node_stk`.

While the original paper was using this to represent a 2D quadtree, I extended this to be a 3D Octree to fit the purposes of this simulation.

### Simulation Pipeline

Due to the nature of this paper, we are able to not only maintain this structure for culling, but are also able to replace the Uniform Grid for simulation so we still only have one structure we need to maintain. Given this, the new Simulation pipeline is shown in the diagram here and further elaborated in the following sections.

<ASDF ADD PIPELINE DIAGRAM HERE>

### Tree Construction

One detail omitted by this paper is how to construct the initial Octree. To do this, I decided upon a GPU-accelerated bottom-up approach. I went with this as doing so on the GPU given the parallelizabilitly of this algorithm would be much more efficient, and the paper alludes to using a bottom-up approach themselves (without explaining any details about how they did so).

The first part of the construction resulted in creating an initializing our root Node in `node_lst` and initializing our `node_stk` and `part_stk` to include every index, and note the correct head/tail pointers.

The next part of the construction results in creating an initial octree of depth 6, but without any partitions. This is to prevent a large amount of used up space in the beginning when we likely will need to merge a lot of these.
The original attempt at construction worked by having one large block construct the Octree, sharing work within each layer and synchronizing before moving on to the next one. However, this ended up being much more inefficient than the final solution.
This exact construction is done by hardcoding that each node's index will be sequential within a level and then from one level to the next. This allows each node to determine where they are, set the correct child indices and min/max coords without requiring any synchronization.

After this, we have every boid walk themselves down the tree and update the size count of each leaf, but without updating any partitions. This is so we can do a merge step on each layer of the tree (starting from the bottom all the way up) using these counts, therefore fitting the tree topology to match our initial data.

After this, the only final step is creating a kernel over every node which, if it is a leaf, allocates it a dedicated partition buffer for use. It also adds it to an initial active_leaf map and potential leaf parents map (described in more detail in the Active Leaf section).

### Partition

This is the first step of the actual pipeline. This involves having each boid walk down the tree each step and place themselves in their corresponding leaf's partition. This kekrnel works over all boids by just walking down the tree until it finds a leaf, and then doing an atomic add on the node's size to determine the index in the partition to add it's index to.

While doing this, we also keep track of the parent of the closest ancestor of this boid which is greater than the boid interaction distance, and appends it with this boid id to the filter list, and also adds this boid and it's own leaf to the refine list (both explained in greater detail in the next 2 seconds).

### Filter

This kernel happens over all boid-ancestor pairs in the Filter list. The idea is to update the refine list with all leafs that may be within a boid's interaction distance to allow us to do our velocity updates.

ASDF FINISH

### Refinement

This kernel happens over all boid-leaf pairs in the Refine list. The idea is to compare all boids with all boids in these nearby leaves to see if they are within the interaction distance, and then computes velocitiy updates.

ASDF FINISH

### Split

After doing all the computation, we then get to the Topology update steps. The first one run is Split.
This is parallelized over the Active Leaf list (described 2 sections below this), and checks if this node has a size greater than a certain threshold and is less than a max depth parameter (to prevent endless splitting), and decides to split this node.
To do this, it pops 8 values from `node_stk` to populate this node's child list, gives the 0th child its own partition, and then pops 7 values from `part_stk` to populate the rest of them.

### Merge

This is the second step of the Topology update steps. This one is parallelized over the potenial merge candidates list.
This checks every parent of a leaf and, if all children are leaves with a size less than a certain threshold, it "frees" child nodes by pushing their node idx to the `node_stk`, does the same for all child partitions to `part_stk`, except for the 0th child whose partition it takes.

### Active Leaf and Merge Candidates lists

Another detail ommitted by the paper was how to obtain these 2 lists parallized over for Split and Merge. The design we went with is as follows:
First, during construction, this is build initialized as discussed in the `Tree Construction` second.
For every subsequent update, we construct the `active_leaf` and `potential_leaf_parents` off of the previous frame's one.

The relevant buffers we store are as follows:
- `active_leaf`: The current list of active leaves
- `active_leaf_new`: The new list of active leaves for the next frame. This is used as a ping-pong buffer with the previous one.
- `potential_leaf_parents`: List of parents where their 0th child is a leaf.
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
After this, if we see there was a topology update, we do a scan on the `old_leaf_emits` array and combine this result with the array itself to determine with a special scan what should be placed in `active_leaf_new`.
- Case 1: emit value is 8. This means we should place, starting at that index in the scan, all 8 children indices of this node and set the `leaf_parents` to its own value. We update `leafIsFirstChild` for the first one to 1, and rest to 0.
- Case 2: emit value is 0. This means we don't include it in `active_leaf_new`, so we ignore it.
- Case 3: emit value is 1. This means we leave the node unchanged. We then make sure, if size is -1 indicating it was not a leaf (so it was merged), to get the parent by walking down the tree, update it, and update `leafIsFirstChild` accordingly if necessary.

ASDF EXPLAIN POTENTIAL LEAF PARENTS CONSTRUCTION

Another point to note is that, since this only needs to be recreated when we have a topology update, we use an atomicExc on a boolean flag in `Split` and `Merge` to determine if there was a topology update and, if so, we trigger the recreation scheme discussed above.

### Other Performance Optimizations

### Integration with G-PICS and Performance Results

# WebGPU Client

# Networking

# Credits

