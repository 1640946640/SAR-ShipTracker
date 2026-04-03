# SAR-YOLO 模型架构图

此图由配置自动生成，黄色高亮部分为创新模块（SAAC, T-FPN, CSAF, Detect_ReID）。您可以直接在支持 Mermaid 的 Markdown 编辑器（如 VS Code、Typora 或 GitHub）中查看该图并导出为图片。

```mermaid
graph TD
    %% 论文风样式定义 (Academic Paper Style)
    classDef default fill:#F8F9FA,stroke:#343A40,stroke-width:1.5px,color:#212529,font-family:Arial,rx:5px,ry:5px;
    classDef input fill:#E9ECEF,stroke:#6C757D,stroke-width:2px,color:#495057,font-weight:bold;
    classDef innovation fill:#FFF3CD,stroke:#D39E00,stroke-width:2.5px,color:#856404,font-weight:bold,stroke-dasharray: 5 5;
    classDef backbone fill:#E3F2FD,stroke:#4DABF7,stroke-width:1.5px,color:#1864AB;
    classDef neck fill:#F4FCE3,stroke:#69DB7C,stroke-width:1.5px,color:#2B8A3E;
    classDef head fill:#FFF0F6,stroke:#FFA8A8,stroke-width:1.5px,color:#C92A2A;
    classDef label fill:none,stroke:none,color:#495057,font-style:italic,font-size:12px;

    %% 输入节点
    Input(["Input Image\n(SAR Image, CxHxW)"]):::input

    %% 骨干网络 (Backbone)
    subgraph Backbone ["Backbone Feature Extractor"]
        direction TB
        B0["SAAC Block\nStride=2, Ch=64\n(Anti-Speckle)"]:::innovation
        B1["SAAC Block\nStride=2, Ch=128"]:::innovation
        B2["C3k2 Block\nCh=256"]:::backbone
        B3["Conv\nStride=2, Ch=256"]:::backbone
        B4["C3k2 Block\nCh=512"]:::backbone
        B5["Conv\nStride=2, Ch=512"]:::backbone
        B6["C3k2 Block\nCh=512"]:::backbone
        B7["Conv\nStride=2, Ch=1024"]:::backbone
        B8["C3k2 Block\nCh=1024"]:::backbone
        B9["SPPF\nSpatial Pooling"]:::backbone
        B10["C2PSA\nAttention"]:::backbone
    end

    %% 颈部网络 (Neck - 包含时序与跨尺度融合)
    subgraph Neck ["Neck (Temporal & Multi-scale Fusion)"]
        direction TB
        %% P4 分支
        N1["Upsample x2"]:::neck
        N2{"Concat"}:::neck
        N3["C3k2 Block\nCh=512"]:::neck
        
        %% P3 分支 (高分辨率)
        N4["Upsample x2"]:::neck
        N5{"Concat"}:::neck
        N6["C3k2 Block\nCh=256"]:::neck
        N7["T-FPN Buffer\n(Temporal Fusion P3)"]:::innovation
        
        %% P4 下采样分支
        N8["Conv Stride=2"]:::neck
        N9{"Concat"}:::neck
        N10["C3k2 Block\nCh=512"]:::neck
        N11["T-FPN Buffer\n(Temporal Fusion P4)"]:::innovation
        
        %% P5 跨尺度分支 (低分辨率/深层语义)
        N12["Conv Stride=2"]:::neck
        N13(("CSAF\nCross-Scale\nAttention Fusion")):::innovation
        N14["C3k2 Block\nCh=1024"]:::neck
        N15["T-FPN Buffer\n(Temporal Fusion P5)"]:::innovation
    end

    %% 检测头 (Head)
    subgraph Head ["Multi-Task Head"]
        direction TB
        H1(["Detect_ReID Head\nOutput: Bbox + 128D ReID"]):::innovation
    end

## 2. 创新模块内部结构图 (Innovation Modules Detail)

以下三张图详细展示了您提出的三个核心改进模块的内部数据流与工作机制。

### 2.1 SAAC (抗斑点自适应卷积) 内部结构
该模块用于替换 Backbone 前两层的标准卷积，专门针对 SAR 图像的相干斑噪声设计，引入了群归一化(GN)和噪声自适应通道注意力机制。

```mermaid
graph TD
    classDef default fill:#F8F9FA,stroke:#343A40,stroke-width:1.5px,color:#212529,font-family:Arial,rx:5px,ry:5px;
    classDef op fill:#E3F2FD,stroke:#4DABF7,stroke-width:1.5px,color:#1864AB,rx:15px,ry:15px;
    classDef attn fill:#FFF3CD,stroke:#D39E00,stroke-width:2px,color:#856404;

    In(["Input (C, H, W)"]):::default
    
    Conv["Conv2d (k=3, s=2)"]:::op
    GN["GroupNorm (num_groups=8)"]:::op
    SiLU["SiLU Activation"]:::op
    
    subgraph Noise_Adaptive_Attention ["Noise Adaptive Channel Attention"]
        direction TB
        Pool1["AdaptiveAvgPool2d"]:::attn
        Pool2["AdaptiveMaxPool2d"]:::attn
        FC1["Linear (C/16)"]:::attn
        FC2["Linear (C)"]:::attn
        Sigmoid["Sigmoid"]:::attn
    end
    
    Mul(("⊗ Multiply")):::op
    Add(("⊕ Add (Gated Residual)")):::op
    Out(["Output (C_out, H/2, W/2)"]):::default

    In --> Conv --> GN --> SiLU
    
    %% 注意力分支
    SiLU --> Pool1 & Pool2
    Pool1 --> FC1
    Pool2 --> FC1
    FC1 --> FC2 --> Sigmoid
    
    %% 主分支与注意力相乘
    SiLU --> Mul
    Sigmoid --> Mul
    
    %% 门控残差连接 (如果输入输出通道一致且步长为1)
    Mul --> Add
    In -.->|Optional Skip| Add
    Add --> Out
```

### 2.2 T-FPN (时序特征金字塔) 内部结构
该模块位于 Neck 层，用于缓存上一帧($t-1$)的特征，并与当前帧($t$)的特征进行融合，从而利用时序上下文解决弱小目标漏检问题。

```mermaid
graph LR
    classDef default fill:#F8F9FA,stroke:#343A40,stroke-width:1.5px,color:#212529,font-family:Arial,rx:5px,ry:5px;
    classDef curr fill:#E3F2FD,stroke:#4DABF7,stroke-width:1.5px,color:#1864AB;
    classDef prev fill:#F4FCE3,stroke:#69DB7C,stroke-width:1.5px,color:#2B8A3E,stroke-dasharray: 5 5;
    classDef op fill:#FFF0F6,stroke:#FFA8A8,stroke-width:1.5px,color:#C92A2A,rx:15px,ry:15px;

    F_t(["Current Frame Feature\n(t)"]):::curr
    Buffer[("Temporal Buffer\n(Saves t-1 Feature)")]:_prev
    F_t_1(["Previous Frame Feature\n(t-1)"]):::prev
    
    Concat{"Concat (Dim=1)"}:::op
    Conv1x1["1x1 Conv\n(Channel Reduction)"]:::op
    Out(["Fused Feature\n(Sent to Detection Head)"]):::default

    F_t -->|Updates| Buffer
    Buffer -.->|Provides| F_t_1
    
    F_t --> Concat
    F_t_1 --> Concat
    
    Concat --> Conv1x1 --> Out
```

### 2.3 CSAF (跨尺度注意力融合) 内部结构
位于 Neck 的 P5 层之前，接收来自 P3, P4, P5 的多尺度特征，通过空间上采样对齐后，利用通道注意力机制自适应地赋予不同尺度特征权重。

```mermaid
graph TD
    classDef default fill:#F8F9FA,stroke:#343A40,stroke-width:1.5px,color:#212529,font-family:Arial,rx:5px,ry:5px;
    classDef feat fill:#E3F2FD,stroke:#4DABF7,stroke-width:1.5px,color:#1864AB;
    classDef op fill:#FFF3CD,stroke:#D39E00,stroke-width:2px,color:#856404,rx:15px,ry:15px;

    P3(["P3 Feature (High Res)"]):::feat
    P4(["P4 Feature (Mid Res)"]):::feat
    P5(["P5 Feature (Low Res)"]):::feat
    
    Resize3["Bilinear Interpolate\n(Downsample to P5 size)"]:::op
    Resize4["Bilinear Interpolate\n(Downsample to P5 size)"]:::op
    
    Concat{"Concat"}:::op
    Conv1["1x1 Conv (C_out)"]:::op
    
    subgraph Channel_Attention ["Channel Attention"]
        direction LR
        GAP["Global Avg Pool"]:::op
        FC["Conv 1x1 -> ReLU -> Conv 1x1 -> Sigmoid"]:::op
    end
    
    Mul(("⊗ Multiply")):::op
    Out(["Enhanced Multi-scale Feature"]):::default

    P3 --> Resize3 --> Concat
    P4 --> Resize4 --> Concat
    P5 --> Concat
    
    Concat --> Conv1
    Conv1 --> GAP --> FC
    
    Conv1 --> Mul
    FC --> Mul
    Mul --> Out
```
