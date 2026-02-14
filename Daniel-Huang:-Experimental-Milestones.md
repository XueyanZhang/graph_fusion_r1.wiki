# 周会报告
## 20260131:
目前阶段我们缺少了对inductor这个步骤中图融合操作的基本理解(比如基本的生成图的办法和逻辑)，所以需要去跑一些小的模型感受:
1. 看看input output图的打印(有一些较好的参数可以尝试下)，方便人为的理解
2. 至少找到一个目前现有的图融合机制没有办法优化的情况。然后在人为修改后，测试下compile时间的提升(这个人为修改的成功以为着，模型可能会有机会去发现这个融合路径)
3. 需要对其他图融合的paper进行研究(3篇)
    1. 目前图融合的paper是在哪个阶段？
    2. 目前的图融合的研究有无尝试用大模型的？

## 20260212:
1. 在4090上成功使用GPU + CUDA完整的编译和运行
2. 制订了Baseline需要的数据表格: https://docs.google.com/spreadsheets/d/1HGdMg4KGY4sAbCvMVkgxJQTXqOVJ0JHVTiblq8VO6hs/edit?gid=0#gid=0

TODO:

1. 添加GPU运行时间的计算在原本的三个简单测试模型上尝试跑出GPU运行时间
2. 测试Computer Vision类下面的六个模型的运行时间和收集融合前的图和融合后的图
3. 完善excel表格
4. 研究Seepup across one benchmark through different model是如何计算的: https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747

## 20260213
1. 调整了Paper大表的结构
2. 大模型的input会是ir_pre_fusion.txt，input可以仿照compilerR1的压缩input的方法来防止模型上下文限制，可以再仔细阅读compilerR1

TODO:
1. 跑更多的实验(解决数据集下载问题)
2. 研究考虑除了GPU记时，是否需要加入CPU记时
2. can_fuse 深度解析阅读
3. compilerR1: 压缩input, 天然压缩(jason)
4. Gemini(DeepSeek)测试

# 日志
## 20260131:
1. PyTorch compile tutorial
- Speedup 
- Comparison to TorchScript

2. 阅读Scheduler.fuse_nodes()代码片段，理解整个fuse的过程
```
fuse_nodes(nodes)
		-> fuse_nodes_once
		# 运行最多10轮
		# 如果fuse一次还是一样长度，或者长度为1提前停止
				-> get_possible_fusions():
						-> check_all_pairs * 
						# 遍历图中的节点，根据是否共享读写缓冲区（Buffer）等条件，找出所有可能被融合的节点对。
						# 便利用了窗口pytorch中默认最大上下64个nodes，也就是说长度为n的nodes，最多只会有64*n个可能的pairs。
								-> can_fuse(node1, node2)
								# 如果判断为真，那么就会将这个pair加入到possible_fusions中
								# 如果判断为否，那么我们会判断如国node2是一个is_template或者是is_foreach的话会再验证一次(node2,或者node1)
								# 不太懂原因：大概是template和foreach是容器node所以可以包容之前的node把之前的node撞进来		
								# 判定失败的原因: 
								# 1. node1 = node2
								# 2. 特殊节点：FusedMixOrderReductions
								# 3. template 的“快速放行通道” 判定为true
								# 4. GroupedSchedulerNode：禁止再 fuse
								# 5. 顺序依赖检查(很重要)
								# ....很多检查共8大类判断(没有仔细看完)
						-> 第一个loop:
						# 对每个fusable_node, 将node根据它所处的buffer_names(可能不止一个)添加到buffer_names_grouping这个dict里面
						# 因为如果两个 node 根本不共享任何 buffer 那它们很可能 fusion 没收益，甚至没意义
						-> 第二个loop:
						# 在每个 buffer 组里尝试 fusion, check_all_pairs()
						-> 第三个loop:
						# config.aggressive_fusion当这个参数打开时才会运行
						# 按照node.group分一次组(调度器认为这些 node 本来就属于一个更大的逻辑单元)
						-> get_possible_fusions_with_highest_priority 收尾 *
						# 将重复的pairs(注意这里虽然pair是重复的，重复的原因是因为可能是一个buffer.group中的，
						# 也可能是一个node.group中的，这样选出来的候选pairsfusion的方式会不同)
						# 这个function主要是为了挑选出最合适的没有重复的一组node pairs
								-> get_backend(device).get_fusion_pair_priority(node1, node2)
								# 分组priority的核心方程，没仔细看，感觉是个API接口，给后端backend(CPU/CUDA)
								# 先找到当前device的backend，然后动态去调用backend的get_fusion_pair_priority
								# 注意这个文档里的get_fusion_pair_priority，默认返回0，但是这个地方是动态调用
						-> score_fusion_key
						# 对highest_priority组中的node进行score
						# 对每一个候选融合对，使用 V.choices.score_fusion() 计算一个优先级分数。
						# 该分数通常基于融合后可以节省的内存带宽。所有候选对根据分数从高到低排序。
								-> V.choices.score_fusion()
								# Our current score is based on:
				        # The type of fusion (template/reduction/etc)
				        # Estimate of the saved memory operations
				        # Fusions closer together in original graph order
				-> _try_fusion_pairs
				# 没仔细看，真正的尝试候选融合node pair的地方
				# 前面score_fusion_key出来的顺序非常非常重要因为顺序代表了融合的先后
				# 比如我们有候选(A,B); (B,C)先融合了(A,B)那就没有办法再融合(B,C)了。
```
3. 制作PyTorch Graph Fusion Visualizer
4. Fusion 搜索导致编译时间爆炸: https://github.com/pytorch/pytorch/issues/154652

## 20260212:
1.  TorchInductor Benchmark Speedup 计算方式总结: 
- Geometric mean speedup over eager (of passing models)
- 先对**每个成功运行的模型**计算 **speedup = eager 时间 / compiler 时间**
- **只保留通过（passing）的模型**
- 对这些 speedup 取**几何平均（geometric mean）**作为总体提升
2. 在跑torchbenchmark遇到有些模型的数据集没有生成，需要在torchbench里面run python install.py，但是遇到了customer本地PyTorch版本不支持的情况，解决办法是我换了个conda环境install了官方版本的pytorch成功下载了再切换回了原环境。环境名字: tb_official

# Reading Materials:

20260123:

1. https://openai.com/index/triton/
2. https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf
3. https://arxiv.org/abs/2405.05751

20260125:

1. Tables for diffrent Benchmark: https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747
2. https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html 
3. https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamo_overview.html
4. A torch compile tool written by Tsinghua University: https://github.com/thuml/depyf
5. torch.compile教程以及记时工具: https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html 
6. https://blog.vllm.ai/2025/08/20/torch-compile.html

20260212:

1. TorchBench: https://arxiv.org/abs/2304.14226
2. can_fuse 流程深度解析: https://www.cnblogs.com/notlate-cn/p/19423327


