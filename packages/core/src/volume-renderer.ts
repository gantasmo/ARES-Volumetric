import { invert } from './camera.js';
import type { Aabb } from './quant.js';
import { validateVolume, type VoxelVolume } from './volume.js';

const vertex=`#version 300 es
precision highp float;
out vec2 uv;
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);uv=p;gl_Position=vec4(p*2.-1.,0.,1.);}`;
const fragment=`#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 uv;out vec4 color;
uniform sampler3D field;
uniform mat4 inverseVP;
uniform vec3 lo,hi,dimensions;
uniform float logDensityMax;
uniform int steps;
void main(){
 vec2 ndc=uv*2.-1.;vec4 a=inverseVP*vec4(ndc,0.,1.);vec4 b=inverseVP*vec4(ndc,1.,1.);
 vec3 origin=a.xyz/a.w;vec3 direction=normalize(b.xyz/b.w-origin);
 vec3 safe=sign(direction)*max(abs(direction),vec3(1e-8));
 safe=mix(safe,vec3(1e-8),equal(safe,vec3(0.)));
 vec3 t0=(lo-origin)/safe,t1=(hi-origin)/safe;
 vec3 enter=min(t0,t1),leave=max(t0,t1);
 float begin=max(0.,max(enter.x,max(enter.y,enter.z))),end=min(leave.x,min(leave.y,leave.z));
 if(end<=begin){color=vec4(0.,0.,0.,1.);return;}
 float delta=(end-begin)/float(steps),trans=1.;vec3 rgb=vec3(0.);
 for(int i=0;i<1024;i++){
  if(i>=steps||trans<.001)break;
  vec3 point=origin+direction*(begin+(float(i)+.5)*delta);
  vec3 coord=(point-lo)/(hi-lo);
  // align_corners=true lattice interpolation, expressed in GL texel coordinates.
  coord=(coord*(dimensions-1.)+.5)/dimensions;
  vec4 value=texture(field,coord);
  float sigma=exp(value.a*logDensityMax)-1.;float alpha=1.-exp(-sigma*delta);
  rgb+=trans*alpha*value.rgb;trans*=1.-alpha;
 }
 color=vec4(rgb,1.);
}`;

/** Shared-volume ray integration. The matrix uses ARES/WebGPU depth [0,1]. */
export class VolumeRenderer {
  private program: WebGLProgram;
  private texture: WebGLTexture;
  private vao: WebGLVertexArrayObject;
  private volume: VoxelVolume | null=null;
  constructor(private gl: WebGL2RenderingContext){
    const shaders=[this.shader(gl.VERTEX_SHADER,vertex),this.shader(gl.FRAGMENT_SHADER,fragment)];
    const program=gl.createProgram();if(!program)throw new Error('Volume shader allocation failed');
    for(const shader of shaders)gl.attachShader(program,shader);gl.linkProgram(program);
    for(const shader of shaders)gl.deleteShader(shader);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program)??'Volume shader link failed');
    this.program=program;
    const texture=gl.createTexture(),vao=gl.createVertexArray();if(!texture||!vao)throw new Error('Volume GPU allocation failed');
    this.texture=texture;this.vao=vao;
  }
  private shader(type:number,source:string):WebGLShader{
    const gl=this.gl,s=gl.createShader(type);if(!s)throw new Error('Volume shader allocation failed');
    gl.shaderSource(s,source);gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(s)??'Volume shader compilation failed');
    return s;
  }
  upload(volume:VoxelVolume):void{
    validateVolume(volume);const gl=this.gl;
    if(volume.dimensions.some(n=>n>gl.getParameter(gl.MAX_3D_TEXTURE_SIZE)))throw new Error('Volume exceeds GPU texture limits');
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_3D,this.texture);
    gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);gl.texParameteri(gl.TEXTURE_3D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
    for(const axis of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T,gl.TEXTURE_WRAP_R])gl.texParameteri(gl.TEXTURE_3D,axis,gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
    gl.texImage3D(gl.TEXTURE_3D,0,gl.RGBA8,...volume.dimensions,0,gl.RGBA,gl.UNSIGNED_BYTE,volume.rgba);
    this.volume=volume;
  }
  render(viewProj:Float32Array,box:Aabb,steps=384):void{
    const gl=this.gl,v=this.volume,inv=invert(viewProj);if(!v||!inv)return;
    if(!Number.isInteger(steps)||steps<8||steps>1024)throw new Error('Volume ray steps must be in 8..1024');
    gl.viewport(0,0,gl.drawingBufferWidth,gl.drawingBufferHeight);
    gl.disable(gl.DEPTH_TEST);gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(this.vao);gl.useProgram(this.program);
    const uniform=(name:string)=>gl.getUniformLocation(this.program,name);
    gl.uniformMatrix4fv(uniform('inverseVP'),false,inv);
    gl.uniform3fv(uniform('lo'),box.min);gl.uniform3fv(uniform('hi'),box.max);gl.uniform3fv(uniform('dimensions'),v.dimensions);
    gl.uniform1f(uniform('logDensityMax'),Math.log1p(v.densityMax));gl.uniform1i(uniform('steps'),steps);
    gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_3D,this.texture);gl.uniform1i(uniform('field'),0);
    gl.drawArrays(gl.TRIANGLES,0,3);gl.bindVertexArray(null);gl.enable(gl.DEPTH_TEST);
  }
  dispose():void{this.gl.deleteTexture(this.texture);this.gl.deleteProgram(this.program);this.gl.deleteVertexArray(this.vao);this.volume=null;}
}
