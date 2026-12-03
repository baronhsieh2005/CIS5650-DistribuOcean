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
This project is focused on making a general system that allows multiple users to **view** and **interact** with the same large scale simulation in an **efficient** manner. This is attempting to solve a general problem that can be applied to many different AR/VR/Multiplayer game settings.
In specific, this is focusing on giving access to a common complex, large-data system  via multiple lower-end systems that couldn't handle simulating the whole thing Peer to Peer amongst themselves.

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

### Performance Optimization

## Optimized Dynamic Updating Octree (GLINT)

### Why GLINT over G-PICS Tree?

### What is GLINT

### Simulation Pipeline

### Tree Construction

### Partition

### Filter

### Refinement

### Split

### Merge

### Active Leaf and Merge Candidates lists

### Other Performance Optimizations

### Integration with G-PICS and Performance Results

# WebGPU Client

# Networking

# Credits

