import { boidRenderSrc, networkBoidRenderSrc } from '../shaders/shaders';
import type { CameraViewport } from '../stage/networkCameraMath';

interface CameraBindings {
  readonly layout: GPUBindGroupLayout;
  readonly bindGroup: GPUBindGroup;
}

export class BoidRenderer {
  private readonly pipeline: GPURenderPipeline;
  private depthTexture: GPUTexture | undefined;
  private depthWidth = 0;
  private depthHeight = 0;

  constructor(
    private readonly device: GPUDevice,
    private readonly context: GPUCanvasContext,
    private readonly canvas: HTMLCanvasElement,
    private readonly camera: CameraBindings,
    format: GPUTextureFormat,
    private readonly network?: CameraBindings,
  ) {
    const module=device.createShaderModule({label:'instanced boids renderer',code:network ? networkBoidRenderSrc : boidRenderSrc});
    this.pipeline=device.createRenderPipeline({
      label:'boids perspective instanced triangles',
      layout:device.createPipelineLayout({bindGroupLayouts:network ? [camera.layout, network.layout] : [camera.layout]}),
      vertex:{module,entryPoint:network ? 'networkVertex' : 'vertex',buffers:[{
        arrayStride:32,stepMode:'instance',attributes:[
          {shaderLocation:0,offset:0,format:'float32x4'},
          {shaderLocation:1,offset:16,format:'float32x4'},
        ],
      }]},
      fragment:{module,entryPoint:'fragment',targets:[{format}]},
      primitive:{topology:'triangle-list',cullMode:'none'},
      depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'less'},
    });
  }

  private getDepthView(): GPUTextureView {
    if (!this.depthTexture || this.depthWidth !== this.canvas.width || this.depthHeight !== this.canvas.height) {
      this.depthTexture?.destroy();
      this.depthWidth=this.canvas.width; this.depthHeight=this.canvas.height;
      this.depthTexture=this.device.createTexture({
        label:'boids depth',size:[this.depthWidth,this.depthHeight],
        format:'depth24plus',usage:GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    return this.depthTexture.createView();
  }

  destroy(): void {
    this.depthTexture?.destroy();
    this.depthTexture = undefined;
  }

  draw(encoder: GPUCommandEncoder, vertexBuffer: GPUBuffer, count: number, viewport?: CameraViewport,
    cameraBindGroup = this.camera.bindGroup, networkBindGroup = this.network?.bindGroup): void {
    const pass=encoder.beginRenderPass({
      label:'boids draw',
      colorAttachments:[{
        view:this.context.getCurrentTexture().createView(),
        clearValue:{r:0.018,g:0.03,b:0.052,a:1},loadOp:'clear',storeOp:'store',
      }],
      depthStencilAttachment:{
        view:this.getDepthView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store',
      },
    });
    if (viewport) {
      pass.setViewport(viewport.x, viewport.y, viewport.width, viewport.height, 0, 1);
    }

    this.drawBoids(pass, vertexBuffer, count, cameraBindGroup, networkBindGroup);
    pass.end();
  }

  drawBoids(pass: GPURenderPassEncoder, vertexBuffer: GPUBuffer, count: number,
    cameraBindGroup = this.camera.bindGroup, networkBindGroup = this.network?.bindGroup): void {
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, cameraBindGroup);
      if (networkBindGroup) pass.setBindGroup(1, networkBindGroup);
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(3, count);
  }
}
