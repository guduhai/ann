
#include <vulkan/vulkan.h>
#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
#include <stdexcept>
using Clock=std::chrono::steady_clock;
static void ck(VkResult r){if(r!=VK_SUCCESS)throw std::runtime_error("Vulkan error "+std::to_string(r));}
struct Buffer{VkBuffer b;VkDeviceMemory m;void*p;};
static float neon(const float*x,const float*q){float32x4_t sum=vdupq_n_f32(0);for(int d=0;d<128;d+=4){auto z=vsubq_f32(vld1q_f32(x+d),vld1q_f32(q+d));sum=vaddq_f32(sum,vmulq_f32(z,z));}return vaddvq_f32(sum);}
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("usage: pi_gpu_bench distance.spv");
 setbuf(stdout,nullptr);
 VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};ai.pApplicationName="ann-pi-gpu";ai.apiVersion=VK_API_VERSION_1_1;
 VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&ai;VkInstance inst;ck(vkCreateInstance(&ici,nullptr,&inst));
 uint32_t count=0;ck(vkEnumeratePhysicalDevices(inst,&count,nullptr));std::vector<VkPhysicalDevice>devs(count);ck(vkEnumeratePhysicalDevices(inst,&count,devs.data()));
 VkPhysicalDevice pd=VK_NULL_HANDLE;uint32_t family=0;
 for(auto d:devs){VkPhysicalDeviceProperties prop;vkGetPhysicalDeviceProperties(d,&prop);printf("# device=%s type=%u vendor=%u driver=%u\n",prop.deviceName,prop.deviceType,prop.vendorID,prop.driverVersion);
  if(prop.deviceType!=VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU&&prop.deviceType!=VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)continue;
  uint32_t n;vkGetPhysicalDeviceQueueFamilyProperties(d,&n,nullptr);std::vector<VkQueueFamilyProperties>qp(n);vkGetPhysicalDeviceQueueFamilyProperties(d,&n,qp.data());
  for(uint32_t i=0;i<n;i++)if(qp[i].queueFlags&VK_QUEUE_COMPUTE_BIT){pd=d;family=i;break;}if(pd)break;
 }
 if(!pd)throw std::runtime_error("No hardware GPU; CPU/software Vulkan fallback rejected");
 float priority=1;VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qi.queueFamilyIndex=family;qi.queueCount=1;qi.pQueuePriorities=&priority;
 VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};di.queueCreateInfoCount=1;di.pQueueCreateInfos=&qi;VkDevice device;ck(vkCreateDevice(pd,&di,nullptr,&device));VkQueue queue;vkGetDeviceQueue(device,family,0,&queue);
 VkPhysicalDeviceMemoryProperties mp;vkGetPhysicalDeviceMemoryProperties(pd,&mp);
 auto buffer=[&](VkDeviceSize size){Buffer r{};VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;ck(vkCreateBuffer(device,&bi,nullptr,&r.b));VkMemoryRequirements req;vkGetBufferMemoryRequirements(device,r.b,&req);uint32_t type=UINT32_MAX;
  for(uint32_t i=0;i<mp.memoryTypeCount;i++)if((req.memoryTypeBits&(1u<<i))&&((mp.memoryTypes[i].propertyFlags&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))){type=i;break;}
  if(type==UINT32_MAX)throw std::runtime_error("No coherent shared memory");
  VkMemoryAllocateInfo mi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};mi.allocationSize=req.size;mi.memoryTypeIndex=type;ck(vkAllocateMemory(device,&mi,nullptr,&r.m));ck(vkBindBufferMemory(device,r.b,r.m,0));ck(vkMapMemory(device,r.m,0,size,0,&r.p));return r;};
 const int maxn=8192,maxq=8,dim=128;Buffer base=buffer(maxn*dim*4),query=buffer(maxq*dim*4),output=buffer(maxn*maxq*4);
 std::vector<float>x(maxn*dim),q(maxq*dim),got(maxn*maxq);std::mt19937 rng(20261201);std::uniform_real_distribution<float>dist(-1,1);for(auto&v:x)v=dist(rng);for(auto&v:q)v=dist(rng);memcpy(x.data(),q.data(),dim*4);auto upload=Clock::now();for(int d=0;d<dim;d++)for(int i=0;i<maxn;i++)((float*)base.p)[d*maxn+i]=x[i*dim+d];printf("# base_upload_us=%.3f bytes=%zu\n",elapsed(upload),x.size()*4);
 VkDescriptorSetLayoutBinding bindings[3]{};for(int i=0;i<3;i++){bindings[i].binding=i;bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[i].descriptorCount=1;bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
 VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=3;li.pBindings=bindings;VkDescriptorSetLayout layout;ck(vkCreateDescriptorSetLayout(device,&li,nullptr,&layout));
 VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,16};VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&layout;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&range;VkPipelineLayout pl;ck(vkCreatePipelineLayout(device,&pli,nullptr,&pl));
 std::ifstream f(argv[1],std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("shader missing");size_t bytes=f.tellg();std::vector<uint32_t>spv((bytes+3)/4);f.seekg(0);f.read((char*)spv.data(),bytes);
 VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};si.codeSize=bytes;si.pCode=spv.data();VkShaderModule shader;ck(vkCreateShaderModule(device,&si,nullptr,&shader));
 VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;pci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pci.stage.module=shader;pci.stage.pName="main";pci.layout=pl;VkPipeline pipeline;ck(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pci,nullptr,&pipeline));
 VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dpi.maxSets=1;dpi.poolSizeCount=1;dpi.pPoolSizes=&size;VkDescriptorPool pool;ck(vkCreateDescriptorPool(device,&dpi,nullptr,&pool));VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=pool;da.descriptorSetCount=1;da.pSetLayouts=&layout;VkDescriptorSet ds;ck(vkAllocateDescriptorSets(device,&da,&ds));
 VkDescriptorBufferInfo db[3]={{base.b,0,VK_WHOLE_SIZE},{query.b,0,VK_WHOLE_SIZE},{output.b,0,VK_WHOLE_SIZE}};VkWriteDescriptorSet wr[3]{};for(int i=0;i<3;i++){wr[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;wr[i].dstSet=ds;wr[i].dstBinding=i;wr[i].descriptorCount=1;wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[i].pBufferInfo=&db[i];}vkUpdateDescriptorSets(device,3,wr,0,nullptr);
 VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.queueFamilyIndex=family;cpi.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;VkCommandPool cp;ck(vkCreateCommandPool(device,&cpi,nullptr,&cp));VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=cp;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;VkCommandBuffer cb;ck(vkAllocateCommandBuffers(device,&ca,&cb));VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence fence;ck(vkCreateFence(device,&fi,nullptr,&fence));
 printf("queries,candidates,backend,median_us,max_abs_error,max_relative_error\n");bool pass=true;volatile float sink=0;
 for(int nq:{1,8})for(int n:{33,128,8192}){
  ck(vkResetCommandBuffer(cb,0));VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};ck(vkBeginCommandBuffer(cb,&begin));
  vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&ds,0,nullptr);uint32_t params[4]={(uint32_t)n,(uint32_t)nq,128,(uint32_t)maxn};vkCmdPushConstants(cb,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,16,params);vkCmdDispatch(cb,(n+63)/64,nq,1);
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);ck(vkEndCommandBuffer(cb));
  for(int mode=0;mode<2;mode++){std::vector<double>times;for(int rep=-2;rep<7;rep++){auto start=Clock::now();
    if(!mode){for(int j=0;j<nq;j++)for(int i=0;i<n;i++)got[j*n+i]=neon(x.data()+i*dim,q.data()+j*dim);}
    else{memcpy(query.p,q.data(),nq*dim*4);ck(vkResetFences(device,1,&fence));VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&cb;ck(vkQueueSubmit(queue,1,&submit,fence));ck(vkWaitForFences(device,1,&fence,VK_TRUE,10000000000ull));memcpy(got.data(),output.p,n*nq*4);}
    double dt=elapsed(start);sink+=got[0];if(rep>=0)times.push_back(dt);}
   double ae=0,re=0;for(int j=0;j<nq;j++)for(int i=0;i<n;i++){double ref=0;for(int d=0;d<dim;d++){double z=(double)x[i*dim+d]-q[j*dim+d];ref+=z*z;}double a=fabs(got[j*n+i]-ref);ae=std::max(ae,a);re=std::max(re,a/std::max(1e-12,fabs(ref)));if(!std::isfinite(got[j*n+i])||a>1e-4+1e-5*fabs(ref))pass=false;}
   std::sort(times.begin(),times.end());printf("%d,%d,%s,%.3f,%.9g,%.9g\n",nq,n,mode?"vulkan_gpu":"cpu_neon",times[times.size()/2],ae,re);
  }
 }
 ck(vkDeviceWaitIdle(device));vkDestroyFence(device,fence,nullptr);vkDestroyCommandPool(device,cp,nullptr);vkDestroyDescriptorPool(device,pool,nullptr);vkDestroyPipeline(device,pipeline,nullptr);vkDestroyShaderModule(device,shader,nullptr);vkDestroyPipelineLayout(device,pl,nullptr);vkDestroyDescriptorSetLayout(device,layout,nullptr);
 for(auto b:{base,query,output}){vkUnmapMemory(device,b.m);vkDestroyBuffer(device,b.b,nullptr);vkFreeMemory(device,b.m,nullptr);}vkDestroyDevice(device,nullptr);vkDestroyInstance(inst,nullptr);
 printf("# hardware_gpu=YES correctness=%s sink=%g\n",pass?"PASS":"FAIL",sink);return pass?0:2;
 }catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
