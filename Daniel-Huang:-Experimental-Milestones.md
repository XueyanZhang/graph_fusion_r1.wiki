# 周会报告
目前阶段我们缺少了对inductor这个步骤中图融合操作的基本理解(比如基本的生成图的办法和逻辑)，所以需要去跑一些小的模型感受:
1. 看看input output图的打印(有一些较好的参数可以尝试下)，方便人为的理解
2. 至少找到一个目前现有的图融合机制没有办法优化的情况。然后在人为修改后，测试下compile时间的提升(这个人为修改的成功以为着，模型可能会有机会去发现这个融合路径)
3. 需要对其他图融合的paper进行研究(3篇)
    1. 目前图融合的paper是在哪个阶段？
    2. 目前的图融合的研究有无尝试用大模型的？


# Reading Materials:

20260123:

1. https://openai.com/index/triton/
2. https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf
3. https://arxiv.org/abs/2405.05751

20260125:

1. https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747
2. https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html 
3. https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_dynamo_overview.html
4. A torch compile tool written by Tsinghua University: https://github.com/thuml/depyf
5. https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html 
6. https://blog.vllm.ai/2025/08/20/torch-compile.html

