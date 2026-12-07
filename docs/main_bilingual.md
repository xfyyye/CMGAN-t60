<!-- Generated from frozen main_zh.md; source sha256: f9d1fbd3b1adbdeeaeaff98a3ff55f92171814f8e2346cd6fec016dc78cdce58 -->

> 对照说明：中文保留主稿原文；每个单元附对应英文。公式与图件共享。以下编辑状态备注属于工作说明，不进入投稿正文。

<!-- BEGIN U001 source-lines 1-1 -->

**中文原文**

# DACT-KAN：采用 Fourier-KAN 回归头的去噪辅助时频 Conformer 盲混响时间估计方法

**English**

# DACT-KAN: A Denoising-Aided Time–Frequency Conformer with Fourier-KAN for Blind Reverberation Time Estimation

<!-- END U001 -->

<!-- BEGIN U002 source-lines 3-3 -->

**中文原文**

**作者：** 谢欣妮、陆锡堃、桑晋秋（华东师范大学）

**English**

**Authors:** Xinni Xie, Xikun Lu, and Jinqiu Sang (East China Normal University)

<!-- END U002 -->

<!-- BEGIN U003 source-lines 5-6 -->

**源稿编辑备注（不进入投稿正文）**

> **本文档为中文主稿。** `docs/main_bilingual.md` 与 `docs/main.tex` 分别为对应的中英文对照稿与英文 LaTeX 稿。
> 主模型及表 5 的三组消融采用 seed=42 的训练结果；MLP 对照采用参数量匹配、dropout=0.1 的配置。表 3 保留单任务 KAN 基线（RMSE 111.45 ms）；图 10 和表 6 的主模型结果已统一。

<!-- END U003 -->

<!-- BEGIN U004 source-lines 8-8 -->

---

<!-- END U004 -->

<!-- BEGIN U005 source-lines 10-10 -->

**中文原文**

## 摘要

**English**

## Abstract

<!-- END U005 -->

<!-- BEGIN U006 source-lines 12-12 -->

**中文原文**

噪声对晚期混响衰减信息的掩蔽增加了盲混响时间（$T_{60}$）估计的难度。本文提出一种基于共享时频 Conformer 的去噪辅助多任务学习框架 DACT-KAN（Denoising-Aided Conformer for $T_{60}$ Estimation with a Fourier-KAN Head），其 $T_{60}$ 回归分支与无噪混响语音重建分支并行读取共享特征，并进行端到端联合训练。回归分支通过多统计量池化聚合时频特征，并采用两层傅里叶基 Kolmogorov–Arnold 网络（Fourier-KAN）预测 $T_{60}$。在涵盖仿真与实测房间脉冲响应、已见与未见噪声的四个测试集上，所提模型的均方根误差（RMSE）和平均绝对误差（MAE）均低于三种对比方法，四集平均值分别为 92.32 ms 和 55.08 ms。消融实验表明，在采用相同多层感知机（MLP）回归头的条件下，去噪辅助多任务模型相比单任务模型的平均 RMSE 降低 10.8%；在多任务设置下，Fourier-KAN 回归头相比参数量接近、dropout 概率相同的 MLP 回归头进一步降低平均 RMSE 5.1%。

**English**

Noise masks information about late reverberation decay, making blind reverberation time ($T_{60}$) estimation more difficult. This paper presents DACT-KAN (Denoising-Aided Conformer for $T_{60}$ Estimation with a Fourier-KAN Head), a denoising-aided multi-task learning framework based on a shared time–frequency Conformer. Its $T_{60}$ regression and noise-free reverberant speech reconstruction branches receive the shared features in parallel and are jointly trained end to end. The regression branch aggregates time–frequency features through multi-statistic pooling and predicts $T_{60}$ using a two-layer Fourier-based Kolmogorov–Arnold network (Fourier-KAN). On four test sets covering simulated and measured room impulse responses and seen and unseen noise, the proposed model achieves lower root mean squared error (RMSE) and mean absolute error (MAE) than three external baselines. The corresponding averages across the four test sets are 92.32 ms and 55.08 ms, respectively. Ablation experiments show that, with the same multilayer perceptron (MLP) regression head, denoising-aided multi-task learning reduces the average RMSE by 10.8% relative to single-task learning. In the multi-task setting, the Fourier-KAN regression head achieves a further 5.1% reduction in average RMSE compared with an MLP regression head with a similar number of parameters and the same dropout rate.

<!-- END U006 -->

<!-- BEGIN U007 source-lines 14-14 -->

**中文原文**

**关键词：** 盲混响时间估计；多任务学习；去噪辅助监督；时频 Conformer；Fourier-KAN

**English**

**Keywords:** blind reverberation time estimation; multi-task learning; denoising auxiliary supervision; time–frequency Conformer; Fourier-KAN

<!-- END U007 -->

<!-- BEGIN U008 source-lines 16-16 -->

---

<!-- END U008 -->

<!-- BEGIN U009 source-lines 18-18 -->

**中文原文**

## 1 引言

**English**

## 1 Introduction

<!-- END U009 -->

<!-- BEGIN U010 source-lines 20-20 -->

**中文原文**

当声源在一个封闭空间中发声时，接收端不仅捕获直达声，还会接收到来自周围壁面的大量反射声（Kuttruff 等，2013）。这些反射声随时间衰减，共同构成房间的混响。声源停止后，声能衰减 60 dB 所需的时间被定义为混响时间 $T_{60}$（ISO 3382-2，2008）。作为一个概括房间能量衰减行为的标量，$T_{60}$ 是表征封闭空间声学属性最常用的参数之一，直接影响语音质量、可懂度，以及去混响、语音识别、声源定位、虚拟/增强现实渲染等下游音频应用的性能（Benzeghiba 等，2007；Anthes 等，2016）。标准化测量 $T_{60}$ 的方法包括中断噪声法与积分脉冲响应法（Schroeder，1965），二者均需要全向声源、校准过的传声器与训练有素的操作人员。但这类现场测量既不便携，在大规模或原位测量场景下又成本高昂、实现复杂。因此，*盲*估计方法应运而生：在没有任何专用激励信号或房间几何先验的前提下，直接从录制的语音信号中推断 $T_{60}$（Eaton 等，2016）。

**English**

When a source emits sound in an enclosed space, the receiver captures both the direct sound and numerous reflections from the surrounding surfaces (Kuttruff and Mommertz, 2013). These reflections decay over time and together form room reverberation. Reverberation time, $T_{60}$, is defined as the time required for the sound energy to decay by 60 dB after the source stops emitting sound (ISO 3382-2, 2008). As a scalar summary of room energy decay, $T_{60}$ is one of the most widely used parameters for characterising the acoustic properties of enclosed spaces. It directly affects speech quality and intelligibility, as well as the performance of downstream audio applications, including dereverberation, speech recognition, sound source localisation, and virtual/augmented reality rendering (Benzeghiba et al., 2007; Anthes et al., 2016). Standardised methods for measuring $T_{60}$ include the interrupted-noise method and the integrated impulse response method (Schroeder, 1965). Both require an omnidirectional sound source, calibrated microphones, and trained operators. However, these measurement setups lack portability, and large-scale or in situ measurements are costly and complex to carry out. This has motivated *blind* estimation methods that infer $T_{60}$ directly from recorded speech without dedicated excitation signals or prior knowledge of room geometry (Eaton et al., 2016).

<!-- END U010 -->

<!-- BEGIN U011 source-lines 22-22 -->

**中文原文**

传统盲 $T_{60}$ 估计主要利用语音中的衰减统计与预先设计的声学线索。基于模型的方法对房间脉冲响应（RIR）的晚期衰减作统计假设，例如将其表示为阻尼高斯过程，再由衰减速率估计混响时间（Polack，1988；Ratnam 等，2003）。基于特征的方法则建立信号衰减率分布、时间动态等声学描述子与房间参数之间的映射（Wen 等，2008；Falk 等，2010）。这两类方法从不同角度利用混响对语音造成的变化，但在含噪录音中，能量较弱的晚期衰减容易被噪声掩蔽，使相关线索的提取更加困难。已有研究通过谱衰减分布等设计提高噪声鲁棒性（Eaton 等，2013）；ACE 挑战赛的系统比较也表明，低信噪比（SNR）条件仍是盲混响时间估计的重要挑战（Eaton 等，2016）。

**English**

Traditional blind $T_{60}$ estimation mainly uses decay statistics and predefined acoustic cues in speech. Model-based methods make statistical assumptions about the late decay of the room impulse response (RIR). For example, they represent it as a damped Gaussian process and estimate reverberation time from the decay rate (Polack, 1988; Ratnam et al., 2003). Feature-based methods instead map acoustic descriptors, such as distributions of signal decay rates and temporal dynamics, to room parameters (Wen et al., 2008; Falk and Chan, 2010). Both types of methods exploit changes in speech caused by reverberation in different ways. In noisy recordings, however, the low-energy late reverberation tail is readily masked by noise, making the relevant cues more difficult to extract. Spectral decay distributions have been used to improve robustness to noise (Eaton et al., 2013). Systematic evaluations in the ACE Challenge also show that low signal-to-noise ratio (SNR) conditions remain an important challenge for blind reverberation time estimation (Eaton et al., 2016).

<!-- END U011 -->

<!-- BEGIN U012 source-lines 24-24 -->

**中文原文**

数据驱动方法将特征提取及其到房间参数的映射纳入可学习的网络，使模型能够从语音的时频表征中学习与混响相关的模式。输入表征是其中一个研究重点。卷积神经网络（CNN）可从 gammatone 等效矩形带宽（equivalent rectangular bandwidth，ERB）子带的对数能量中提取估计混响时间所需的特征（Gamper 等，2018）。除能量类特征外，相位及其变化也被用于提供补充信息，并在混响时间和房间体积的单参数与联合估计中进行比较（Ick 等，2023）。能量类表征描述信号在时频平面上的强弱变化，相位特征则补充幅度表征中未包含的信息。这些研究从输入表征层面考察有助于描述房间声学属性的观测信息，为学习式估计提供了不同的输入选择。

**English**

Data-driven methods incorporate feature extraction and the mapping from features to room parameters into a trainable network. This allows models to learn reverberation-related patterns from time–frequency representations of speech. Input representation is one focus of this research. Convolutional neural networks (CNNs) can extract features for reverberation time estimation from the log energies of gammatone equivalent rectangular bandwidth (ERB) subbands (Gamper and Tashev, 2018). Phase and its variations have also been used to provide complementary information. These features have been compared in single-parameter and joint estimation of reverberation time and room volume (Ick et al., 2023). Energy-based representations describe variations in signal strength across time and frequency, whereas phase features provide information absent from magnitude representations. These studies examine which information in the input representation helps describe room acoustical properties and provide alternative inputs for learning-based estimation.

<!-- END U012 -->

<!-- BEGIN U013 source-lines 26-26 -->

**中文原文**

对时频表征的利用还涉及观测序列中的依赖关系。卷积循环神经网络（CRNN）将局部特征提取与时序建模结合，用于变长语音和动态声学条件下的在线估计（Deng 等，2020；Götz 等，2023）。变长输入对应观测时长的差异，动态条件则涉及录音过程中声学环境的变化，两者对时序信息的利用提出了不同需求。为进一步利用跨位置的上下文信息，纯注意力模型将全局依赖建模用于盲房间参数估计；BERP 则在共享编码器中结合注意力与卷积，用于多类房间参数的联合估计（Wang 等，2024；Wang 等，2025）。在 BERP 中，参数特定的预测器分别读取共享特征，通过独立的输出映射完成各参数预测。

**English**

The use of time–frequency representations also involves dependencies within the observed sequence. Convolutional recurrent neural networks (CRNNs) combine local feature extraction with temporal modelling for online estimation from variable-length speech and under dynamic acoustic conditions (Deng et al., 2020; Götz et al., 2023). Variable-length inputs reflect differences in observation duration, whereas dynamic conditions involve changes in the acoustic environment during a recording. These two settings place different demands on the use of temporal information. Pure attention models use global dependency modelling to incorporate context across positions into blind room parameter estimation (Wang et al., 2024). BERP combines attention and convolutions in a shared encoder for joint estimation of multiple types of room parameters (Wang et al., 2025). In BERP, parameter-specific predictors each receive the shared features and use separate output mappings to predict the individual parameters.

<!-- END U013 -->

<!-- BEGIN U199 source-lines 28-28 -->

**中文原文**

针对噪声对混响线索的干扰，已有研究还通过提供去噪相关信息或引入重建监督来辅助参数估计。noise-aware 框架先估计无噪混响语音和噪声的幅度谱，再将二者与原始含噪幅度谱一同输入混响时间估计网络；训练时先预训练成分估计网络，随后联合优化两个网络（Zheng 等，2022）。通过这种组织方式，估计器能够同时利用原始观测与分离得到的成分信息。DAMTL 则在共享特征提取网络中联合学习去噪重建与 $T_{60}$ 回归，利用复数卷积和复数长短时记忆网络处理复频谱，将去噪作为参数估计的辅助任务（Zhang 等，2024）。在这一框架中，去噪重建以额外训练目标的形式参与共享特征的学习，回归分支则从该特征得到混响时间估计。两项研究分别强调成分信息的利用与共享重建监督，体现了去噪辅助学习的不同实现方式。本文沿用这一思路，围绕共享时频表征的构建及其到标量 $T_{60}$ 的回归映射展开网络设计。

**English**

To address the interference of noise with reverberation cues, previous studies have also used denoising-related information or reconstruction supervision to aid parameter estimation. The noise-aware framework first estimates the magnitude spectra of noise-free reverberant speech and noise. These estimates, together with the original noisy magnitude spectrum, are then fed into the reverberation time estimation network. The component estimation network is pretrained before the two networks are jointly optimised (Zheng et al., 2022). This organisation allows the estimator to use both the original observation and information about the separated components. DAMTL jointly learns denoising reconstruction and $T_{60}$ regression in a shared feature extraction network. It uses complex-valued convolutions and complex-valued long short-term memory networks to process complex spectra, with denoising as an auxiliary task for parameter estimation (Zhang et al., 2024). In this framework, denoising reconstruction serves as an additional training objective that contributes to learning the shared features, from which the regression branch estimates reverberation time. The two studies emphasise the use of component information and shared reconstruction supervision, respectively. They illustrate different implementations of denoising-aided learning. Following this approach, we develop our network around shared time–frequency feature learning and the regression mapping from these features to a scalar $T_{60}$.

<!-- END U199 -->

<!-- BEGIN U014 source-lines 30-30 -->

**中文原文**

我们构建一个共享时频 Conformer 特征提取网络的多任务框架 DACT-KAN，使去噪重建分支与 $T_{60}$ 回归分支并行读取共享特征。去噪辅助任务以无噪混响语音为目标，通过逐时频点重建监督参与共享特征的学习；$T_{60}$ 分支则通过多统计量池化聚合共享特征，并采用 Fourier-KAN 回归头完成从聚合特征到标量 $T_{60}$ 的非线性映射。

**English**

We construct DACT-KAN, a multi-task framework with a shared time–frequency Conformer feature extraction network. Its denoising reconstruction branch and $T_{60}$ regression branch receive the shared features in parallel. The auxiliary denoising task targets noise-free reverberant speech and contributes to shared feature learning through reconstruction supervision at each time–frequency bin. The $T_{60}$ branch aggregates the shared features using multi-statistic pooling and employs a Fourier-KAN regression head to map the aggregated features nonlinearly to a scalar $T_{60}$.

<!-- END U014 -->

<!-- BEGIN U015 source-lines 32-32 -->

**中文原文**

本文的主要贡献总结如下。

**English**

The main contributions of this paper are as follows.

<!-- END U015 -->

<!-- BEGIN U016 source-lines 34-36 -->

**中文原文**

1. 我们构建一个基于共享时频 Conformer 的去噪辅助盲 $T_{60}$ 估计框架，通过 $T_{60}$ 回归与无噪混响语音重建的端到端联合训练，共同优化共享特征提取网络。
2. 我们构建一个基于两层 Fourier-KAN 的 $T_{60}$ 回归头，将多统计量池化后的共享特征映射为标量 $T_{60}$。实验结果表明，在所考察的多任务设置下，该回归头相比参数量接近、dropout 概率相同的 MLP 回归头取得更低的估计误差。
3. 我们在由仿真/真实 RIR 与已见/未见噪声构成的四个测试集上，与单任务基线及 BERP、DAMTL、noise-aware 等方法进行比较，并结合分 SNR、分 $T_{60}$ 区间的结果及消融实验，评估所提框架在不同测试条件下的估计表现。

**English**

1. We construct a denoising-aided blind $T_{60}$ estimation framework based on a shared time–frequency Conformer. The shared feature extraction network is optimised end to end through joint training for $T_{60}$ regression and reconstruction of noise-free reverberant speech.
2. We construct a two-layer Fourier-KAN $T_{60}$ regression head that maps the shared features obtained through multi-statistic pooling to a scalar $T_{60}$. Experiments show that, in the multi-task setting examined, this head achieves lower estimation error than an MLP regression head with a similar number of parameters and the same dropout rate.
3. We compare the proposed framework with a single-task baseline and methods including BERP, DAMTL, and noise-aware on four test sets covering simulated and measured RIRs and seen and unseen noise. We evaluate its estimation performance under different test conditions using results grouped by SNR and by $T_{60}$ interval, together with ablation experiments.

<!-- END U016 -->

<!-- BEGIN U017 source-lines 38-38 -->

**中文原文**

本文余下部分组织如下。第 2 节形式化声学信号模型以及 RIR 与 $T_{60}$ 的关系。第 3 节详述所提网络，包括 Conformer 特征提取网络、去噪解码分支、多统计量池化层、Fourier-KAN 回归头以及多任务训练目标。第 4 节介绍数据集、基线与实现细节。第 5 节汇报 $T_{60}$ 估计与去噪的定量结果、消融实验及任务权重敏感性分析。第 6 节总结全文。

**English**

The remainder of this paper is organised as follows. Section 2 formalises the acoustic signal model and the relationship between the RIR and $T_{60}$. Section 3 details the proposed network, including the Conformer feature extraction network, denoising decoder branch, multi-statistic pooling layer, Fourier-KAN regression head, and multi-task training objective. Section 4 describes the datasets, baselines, and implementation details. Section 5 reports quantitative results for $T_{60}$ estimation and denoising, ablation experiments, and task-weight sensitivity analysis. Section 6 concludes the paper.

<!-- END U017 -->

<!-- BEGIN U018 source-lines 38-38 -->

---

<!-- END U018 -->

<!-- BEGIN U019 source-lines 40-40 -->

**中文原文**

## 2 信号模型

**English**

## 2 Signal Model

<!-- END U019 -->

<!-- BEGIN U020 source-lines 42-42 -->

**中文原文**

### 2.1 声学信号模型

**English**

### 2.1 Acoustic Signal Model

<!-- END U020 -->

<!-- BEGIN U021 source-lines 44-44 -->

**中文原文**

设 $s(t)$ 为位置固定的声源发出的无混响语音，$h(t)$ 为从声源位置到传声器的房间脉冲响应（RIR），$n(t)$ 为传声器处捕获的互不相关加性噪声。在时域上，录制的含噪混响信号 $y(t)$ 建模为

**English**

Let $s(t)$ denote the anechoic speech emitted by a sound source at a fixed position, $h(t)$ denote the room impulse response (RIR) from the source to the microphone, and $n(t)$ denote the uncorrelated additive noise captured at the microphone. In the time domain, the recorded noisy reverberant signal $y(t)$ is modelled as

<!-- END U021 -->

<!-- BEGIN U022 source-lines 46-48 -->

**公式（中英共享） / Shared equation**

$$
y(t) = s(t)\ast h(t) + n(t), \tag{1}
$$

<!-- END U022 -->

<!-- BEGIN U023 source-lines 50-50 -->

**中文原文**

其中 $\ast$ 表示卷积。记无噪混响语音为 $r(t)=s(t)\ast h(t)$，其短时傅里叶变换（STFT）为 $R(k,l)$。由 STFT 的线性性，观测复频谱满足 $Y(k,l)=R(k,l)+N(k,l)$，其中 $k$、$l$ 分别索引频点与时间帧，$N(k,l)$ 为噪声的复频谱。

**English**

where $\ast$ denotes convolution. Let $r(t)=s(t)\ast h(t)$ denote the noise-free reverberant speech and $R(k,l)$ its short-time Fourier transform (STFT). By the linearity of the STFT, the observed complex spectrum satisfies $Y(k,l)=R(k,l)+N(k,l)$, where $k$ and $l$ index frequency bins and time frames, respectively, and $N(k,l)$ is the complex spectrum of the noise.

<!-- END U023 -->

<!-- BEGIN U024 source-lines 52-52 -->

**中文原文**

盲 $T_{60}$ 估计旨在学习映射 $\mathcal{F}:Y \mapsto \hat{T}_{60}$，其中 $\hat{T}_{60}$ 表示模型给出的混响时间估计值。推理时仅根据录制信号进行预测，无需已知无混响语音、RIR 或噪声分量。上述 $Y(k,l)$ 为未压缩的观测复频谱；第 3 章中的 $\mathbf Y$ 则表示归一化波形经 STFT 和幅度压缩后得到的复频谱。

**English**

Blind $T_{60}$ estimation aims to learn the mapping $\mathcal{F}:Y \mapsto \hat{T}_{60}$, where $\hat{T}_{60}$ denotes the model's estimate of the reverberation time. At inference, predictions are made solely from the recorded signal, without requiring the anechoic speech, the RIR, or the noise component. Here, $Y(k,l)$ is the uncompressed observed complex spectrum. In Section 3, $\mathbf Y$ denotes the complex spectrum obtained by applying magnitude compression to the STFT of the normalised waveform.

<!-- END U024 -->

<!-- BEGIN U025 source-lines 54-54 -->

**中文原文**

### 2.2 混响时间与 Polack 模型

**English**

### 2.2 Reverberation Time and the Polack Model

<!-- END U025 -->

<!-- BEGIN U026 source-lines 56-56 -->

**中文原文**

要从观测信号 $y(t)$ 估计 $T_{60}$，需要理解 $T_{60}$ 与 RIR $h(t)$ 结构之间的关系。在晚期弥散混响的理想单指数衰减假设下，Polack 模型（Polack，1988）将晚期 RIR 描述为零均值阻尼高斯过程。以下以该晚期段的起点为时间原点，沿用 $h(t)$ 表示该段响应：

**English**

Estimating $T_{60}$ from the observed signal $y(t)$ requires an understanding of the relationship between $T_{60}$ and the structure of the RIR $h(t)$. Under the idealised assumption of a single exponential decay in late diffuse reverberation, the Polack model (Polack, 1988) describes the late RIR as a zero-mean damped Gaussian process. In what follows, the start of the late segment is taken as the time origin, and the notation $h(t)$ is retained for the response within that segment:

<!-- END U026 -->

<!-- BEGIN U027 source-lines 58-60 -->

**公式（中英共享） / Shared equation**

$$
h(t) = b(t)\, e^{-\delta t},\qquad t\geq 0, \tag{2}
$$

<!-- END U027 -->

<!-- BEGIN U028 source-lines 62-62 -->

**中文原文**

其中 $b(t)$ 是方差为 $\sigma_b^{2}$ 的零均值平稳白噪声过程，$\delta>0$ 为房间的阻尼常数。由式 (2) 的二阶统计可得均方能量包络的衰减规律

**English**

where $b(t)$ is a zero-mean stationary white-noise process with variance $\sigma_b^{2}$, and $\delta>0$ is the room damping constant. The second-order statistics of the model in Eq. (2) give the following decay law for the mean-square energy envelope:

<!-- END U028 -->

<!-- BEGIN U029 source-lines 64-66 -->

**公式（中英共享） / Shared equation**

$$
\mathbb{E}\{|h(t)|^{2}\} = \sigma_b^{2}\,e^{-2\delta t}. \tag{3}
$$

<!-- END U029 -->

<!-- BEGIN U030 source-lines 68-68 -->

**中文原文**

由能量衰减 60 dB 的定义，即 $10\log_{10} e^{-2\delta T_{60}} = -60$，可解得混响时间的解析表达式

**English**

Using the definition of a 60 dB energy decay, namely $10\log_{10} e^{-2\delta T_{60}} = -60$, we obtain the following analytical expression for reverberation time:

<!-- END U030 -->

<!-- BEGIN U031 source-lines 70-72 -->

**公式（中英共享） / Shared equation**

$$
T_{60} = \frac{3\ln 10}{\delta}. \tag{4}
$$

<!-- END U031 -->

<!-- BEGIN U032 source-lines 74-74 -->

**中文原文**

基于模型的估计器通过对（估计得到的）能量包络取对数后作线性回归来拟合衰减速率 $\delta$。然而当混响语音被噪声污染时，包络不再为纯指数，$\delta$ 的估计会产生严重偏置，通常导致 $T_{60}$ 被高估（Gaubitch 等，2012）。这一局限正是使用数据驱动方法、直接学习从 $Y(k,l)$ 到 $\hat{T}_{60}$ 映射的动机。

**English**

Model-based estimators fit the decay rate $\delta$ through linear regression on the logarithm of the estimated energy envelope. When reverberant speech is contaminated by noise, however, the envelope is no longer purely exponential. The estimate of $\delta$ becomes severely biased, usually leading to an overestimate of $T_{60}$ (Gaubitch et al., 2012). This limitation motivates data-driven methods that directly learn the mapping from $Y(k,l)$ to $\hat{T}_{60}$.

<!-- END U032 -->

<!-- BEGIN U033 source-lines 76-76 -->

---

<!-- END U033 -->

<!-- BEGIN U034 source-lines 78-78 -->

**中文原文**

## 3 所提方法

**English**

## 3 Proposed Method

<!-- END U034 -->

<!-- BEGIN U035 source-lines 80-80 -->

**中文原文**

### 3.1 所提多任务框架

**English**

### 3.1 Proposed Multi-Task Framework

<!-- END U035 -->

<!-- BEGIN U036 source-lines 82-82 -->

**中文原文**

如图 1 所示，本文构建一种用于盲 $T_{60}$ 估计的去噪辅助多任务框架。含噪混响语音经短时傅里叶变换（STFT）后，由稠密卷积编码器和时频 Conformer 块（TSCB）提取共享时频特征，再并行输入去噪分支与 $T_{60}$ 回归分支。

**English**

As shown in Fig. 1, we construct a denoising-aided multi-task framework for blind $T_{60}$ estimation. The noisy reverberant speech is transformed using the STFT, and a dense convolutional encoder and time–frequency Conformer blocks (TSCBs) extract shared features that are fed in parallel to the denoising and $T_{60}$ regression branches.

<!-- END U036 -->

<!-- BEGIN U037 source-lines 84-84 -->

**中文原文**

去噪分支用幅度掩码与复数残差结构（Cao 等，2022），重建频谱并通过逆短时傅里叶变换（iSTFT）得到去噪语音。该任务以无噪混响语音为重建目标，在去除加性噪声的同时保留混响。$T_{60}$ 分支直接读取共享特征，经多统计量池化和 Fourier-KAN 回归头得到混响时间估计。

**English**

The denoising branch reconstructs the spectrum using magnitude masking and complex residuals (Cao et al., 2022). The reconstructed spectrum is then converted to denoised speech using the inverse STFT (iSTFT). Its reconstruction target is noise-free reverberant speech, so that additive noise is removed while reverberation is retained. The $T_{60}$ branch takes the shared features directly as input and estimates reverberation time through multi-statistic pooling and a Fourier-KAN regression head.

<!-- END U037 -->

<!-- BEGIN U039 source-lines 88-88 -->

![图 1　整体多任务框架](../figures/ch3/proposed_multitask_framework_v8.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U039 -->

<!-- BEGIN U040 source-lines 90-90 -->

**中文原文**

**图 1　所提多任务框架。** 含噪混响语音经 STFT 和共享特征提取网络处理后，分别进入上方的去噪分支与下方的 $T_{60}$ 回归分支。

**English**

**Figure 1. Proposed multi-task framework.** The noisy reverberant speech is first processed using the STFT and the shared feature extraction network. The resulting features are fed in parallel to the upper denoising branch and the lower $T_{60}$ regression branch.

<!-- END U040 -->

<!-- BEGIN U041 source-lines 92-92 -->

**中文原文**

### 3.2 稠密卷积编码器

**English**

### 3.2 Dense Convolutional Encoder

<!-- END U041 -->

<!-- BEGIN U042 source-lines 92-92 -->

**中文原文**

对长度为 $L$ 的单通道输入波形 $y[n]$，首先进行能量归一化：

**English**

A single-channel input waveform $y[n]$ of length $L$ is first energy-normalised:

<!-- END U042 -->

<!-- BEGIN U043 source-lines 96-100 -->

**公式（中英共享） / Shared equation**

$$
\tilde y[n]=c\,y[n],
\qquad
c=\sqrt{\frac{L}{\sum_{n=0}^{L-1}y^2[n]+\varepsilon}}, \tag{5}
$$

<!-- END U043 -->

<!-- BEGIN U044 source-lines 102-102 -->

**中文原文**

其中，$\tilde y[n]$ 为能量归一化后的波形，$c$ 为归一化系数，$\varepsilon>0$ 为数值稳定项。归一化波形经采用 Hamming 窗的短时傅里叶变换得到复频谱，再对其幅度取固定指数 $\gamma$ 次幂（$0<\gamma<1$），相位保持不变。将所得压缩复谱记为 $\mathbf Y\in\mathbb C^{T\times F}$，其中 $T$ 和 $F$ 分别为时间帧数与频点数。其幅度、实部和虚部沿通道维堆叠，构成编码器的三通道输入：

**English**

where $\tilde y[n]$ is the energy-normalised waveform, $c$ is the normalisation coefficient, and $\varepsilon>0$ is a numerical stabilisation term. The normalised waveform is transformed into a complex spectrum using the STFT with a Hamming window. Its magnitude is then raised to a fixed power $\gamma$ ($0<\gamma<1$), while the phase remains unchanged. Denote the resulting compressed complex spectrum by $\mathbf Y\in\mathbb C^{T\times F}$, where $T$ and $F$ are the numbers of time frames and frequency bins, respectively. Its magnitude, real part, and imaginary part are stacked along the channel dimension to form the three-channel encoder input:

<!-- END U044 -->

<!-- BEGIN U045 source-lines 104-113 -->

**公式（中英共享） / Shared equation**

$$
\mathbf X_{\mathrm{in}}
=
\bigl[
|\mathbf Y|,
\operatorname{Re}(\mathbf Y),
\operatorname{Im}(\mathbf Y)
\bigr]
\in\mathbb R^{3\times T\times F}. \tag{6}
$$

<!-- END U045 -->

<!-- BEGIN U046 source-lines 113-113 -->

**中文原文**

如图 2 上方所示，编码器依次进行通道投影、膨胀稠密编码与频率下采样（Cao 等，2022）。输入首先映射至 $C$ 个特征通道。图 2 下方的稠密块中，每层将块输入与此前各层输出沿通道拼接，生成 $C$ 通道特征，块最终返回最后一层的输出。块内频率膨胀率为 $1$，并通过补零保持时频尺寸。各卷积后接实例归一化与参数化 ReLU（PReLU）。末端卷积仅沿频率轴下采样，得到编码器输出：

**English**

As shown in the upper part of Fig. 2, the encoder performs channel projection, dilated dense encoding and frequency downsampling (Cao et al., 2022). The input is first mapped to $C$ feature channels. Within the dense block shown in the lower part of Fig. 2, each layer concatenates the block input and all preceding layer outputs along the channel dimension and produces $C$-channel features. The block returns the output of its final layer. The frequency dilation rate is $1$, and zero-padding preserves the time–frequency dimensions within the block. Each convolution is followed by instance normalisation and a parametric ReLU (PReLU) activation. The final convolution downsamples only along the frequency axis, yielding the encoder output:

<!-- END U046 -->

<!-- BEGIN U049 source-lines 121-128 -->

**公式（中英共享） / Shared equation**

$$
\mathbf F^{(0)}
=
\operatorname{Encoder}(\mathbf X_{\mathrm{in}})
\in\mathbb R^{C\times T\times F'},
\qquad
F'=\left\lceil\frac F2\right\rceil. \tag{7}
$$

<!-- END U049 -->

<!-- BEGIN U050 source-lines 131-131 -->

![图 2　稠密卷积编码器](../figures/ch3/denoise_encoder_v8.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U050 -->

<!-- BEGIN U051 source-lines 133-133 -->

**中文原文**

**图 2　稠密卷积编码器。** 上方为输入投影、膨胀稠密块与频率下采样的处理流程；下方展示时间膨胀率为 1、2、4、8 的四层卷积。圆圈 C 表示沿通道拼接，稠密块最终返回第四层输出。

**English**

**Figure 2. Dense convolutional encoder.** The upper part shows input projection, the dilated dense block, and frequency downsampling; the lower part shows the four convolutional layers with temporal dilation rates of 1, 2, 4, and 8. A circled C denotes channel-wise concatenation, and the dense block returns the output of the fourth layer.

<!-- END U051 -->

<!-- BEGIN U052 source-lines 136-136 -->

**中文原文**

### 3.3 时频 Conformer 块

**English**

### 3.3 Time–Frequency Conformer Block

<!-- END U052 -->

<!-- BEGIN U053 source-lines 132-132 -->

**中文原文**

编码器输出的特征 $\mathbf F^{(0)}\in\mathbb R^{C\times T\times F'}$ 随后送入 $N=2$ 个串联的 TSCB，每个块依次进行时间与频率建模（Cao 等，2022）。

**English**

The encoder output $\mathbf F^{(0)}\in\mathbb R^{C\times T\times F'}$ is passed through $N=2$ cascaded TSCBs, each performing temporal modelling followed by frequency modelling (Cao et al., 2022).

<!-- END U053 -->

<!-- BEGIN U054 source-lines 134-134 -->

**中文原文**

如图 3(a) 所示，每个 TSCB 先将各频率位置的特征组织为 $T\times C$ 序列，再将更新后的特征按时间帧组织为 $F'\times C$ 序列，分别由时间 Conformer 和频率 Conformer 处理。两阶段的 Conformer 结构相同、参数独立，输出均与对应序列输入逐元素相加。频率阶段结束后，特征恢复为 $C\times T\times F'$ 的布局。

**English**

As shown in Fig. 3(a), each TSCB first arranges the features at each frequency position into a $T\times C$ sequence for the temporal Conformer. The updated features are then rearranged at each time frame into an $F'\times C$ sequence for the frequency Conformer. The two Conformers have the same architecture but independent parameters, and each output is added element-wise to its corresponding sequence input. After the frequency stage, the features are restored to the $C\times T\times F'$ layout.

<!-- END U054 -->

<!-- BEGIN U055 source-lines 136-136 -->

**中文原文**

图 3(b) 展示单个 Conformer 的内部结构（Gulati 等，2020）。对输入序列 $\mathbf Z$，其内部计算为

**English**

Figure 3(b) shows the internal structure of a single Conformer (Gulati et al., 2020). For an input sequence $\mathbf Z$, the computation is

<!-- END U055 -->

<!-- BEGIN U056 source-lines 144-157 -->

**公式（中英共享） / Shared equation**

$$
\begin{aligned}
\mathbf Z_1
&=\mathbf Z+\tfrac12\operatorname{FFN}_1(\mathbf Z),\\
\mathbf Z_2
&=\mathbf Z_1+\operatorname{MHSA}(\mathbf Z_1),\\
\mathbf Z_3
&=\mathbf Z_2+\operatorname{Conv}(\mathbf Z_2),\\
\mathbf Z_4
&=\mathbf Z_3+\tfrac12\operatorname{FFN}_2(\mathbf Z_3),\\
\mathcal C(\mathbf Z)
&=\operatorname{LN}_{\mathrm{out}}(\mathbf Z_4),
\end{aligned} \tag{8}
$$

<!-- END U056 -->

<!-- BEGIN U057 source-lines 153-153 -->

**中文原文**

其中，$\mathrm{FFN}_1$、$\mathrm{FFN}_2$ 为采用预归一化和 Swish 激活的逐位置前馈模块，两个前馈残差分支均以 $1/2$ 缩放，构成 Macaron 式结构。$\mathrm{MHSA}$ 为采用 Shaw 式相对位置编码（Shaw 等，2018）的多头自注意力模块，$\mathrm{Conv}$ 为带门控线性单元与批归一化的深度可分离一维卷积模块。$\mathrm{MHSA}$ 和 $\mathrm{Conv}$ 入口均设置层归一化，$\mathrm{LN}_{\mathrm{out}}$ 表示末端层归一化。

**English**

where $\mathrm{FFN}_1$ and $\mathrm{FFN}_2$ are pre-normalised position-wise feed-forward modules with Swish activations. Both feed-forward residual branches are scaled by $1/2$, forming a Macaron-style structure. $\mathrm{MHSA}$ is a multi-head self-attention module with Shaw-style relative positional encoding (Shaw et al., 2018), and $\mathrm{Conv}$ is a depthwise separable one-dimensional convolution module with a gated linear unit and batch normalisation. Both $\mathrm{MHSA}$ and $\mathrm{Conv}$ have layer normalisation at their inputs, and $\mathrm{LN}_{\mathrm{out}}$ denotes the final layer normalisation.

<!-- END U057 -->

<!-- BEGIN U058 source-lines 155-155 -->

**中文原文**

式（8）得到的 Conformer 输出再与对应序列输入进行图 3(a) 所示的外部残差相加。

**English**

The Conformer output from Eq. (8) is then added to the corresponding sequence input through the external residual connection shown in Fig. 3(a).

<!-- END U058 -->

<!-- BEGIN U059 source-lines 157-157 -->

**中文原文**

上述 TSCB 输出共享时频特征 $\mathbf F^{(N)}\in\mathbb R^{C\times T\times F'}$，随后并行输入 $T_{60}$ 回归分支（§3.4）和去噪解码分支（§3.5）。

**English**

The TSCBs produce shared time–frequency features $\mathbf F^{(N)}\in\mathbb R^{C\times T\times F'}$, which are fed in parallel to the $T_{60}$ regression branch (Section 3.4) and the denoising decoder branch (Section 3.5).

<!-- END U059 -->

<!-- BEGIN U060 source-lines 165-165 -->

![图 3　时频 Conformer 块](../figures/ch3/ts_conformer_v12.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U060 -->

<!-- BEGIN U061 source-lines 167-167 -->

**中文原文**

**图 3　时频 Conformer 块（TSCB）。** (a) 时间与频率 Conformer 依次处理共享特征，两个阶段均具有外部残差连接；(b) 单个 Conformer 内部的前馈、自注意力和卷积模块及其残差连接。时间与频率 Conformer 采用相同结构，但参数独立。$B$ 表示批次大小。

**English**

**Figure 3. Time–frequency Conformer block (TSCB).** (a) The temporal and frequency Conformers process the shared features sequentially, with an external residual connection at each stage. (b) The feed-forward, self-attention, and convolution modules within a single Conformer and their residual connections. The temporal and frequency Conformers have the same architecture but independent parameters. $B$ denotes the batch size.

<!-- END U061 -->

<!-- BEGIN U062 source-lines 169-169 -->

**中文原文**

### 3.4 基于 Fourier-KAN 的 $T_{60}$ 回归分支

**English**

### 3.4 Fourier-KAN-Based $T_{60}$ Regression Branch

<!-- END U062 -->

<!-- BEGIN U063 source-lines 165-165 -->

**中文原文**

如图 4(a) 所示，$T_{60}$ 回归分支将共享时频特征映射为每个样本的混响时间估计。对共享特征 $\mathbf F^{(N)}\in\mathbb R^{C\times T\times F'}$（以下省略批次维度），首先沿时间维取平均：

**English**

As shown in Fig. 4(a), the $T_{60}$ regression branch maps the shared time–frequency features to a reverberation time estimate for each sample. For the shared features $\mathbf F^{(N)}\in\mathbb R^{C\times T\times F'}$, with the batch dimension omitted below, we first average along the time dimension:

<!-- END U063 -->

<!-- BEGIN U064 source-lines 173-177 -->

**公式（中英共享） / Shared equation**

$$
\overline F_{c,f}
=
\frac{1}{T}\sum_{t=1}^{T}F^{(N)}_{c,t,f}. \tag{9}
$$

<!-- END U064 -->

<!-- BEGIN U065 source-lines 173-173 -->

**中文原文**

对所得 $\overline{\mathbf F}\in\mathbb R^{C\times F'}$，逐通道计算频率维的均值、最大值与标准差，并拼接为：

**English**

For the resulting $\overline{\mathbf F}\in\mathbb R^{C\times F'}$, the mean, maximum and standard deviation are computed along the frequency dimension within each channel and concatenated as

<!-- END U065 -->

<!-- BEGIN U066 source-lines 181-191 -->

**公式（中英共享） / Shared equation**

$$
\mathbf z
=
\operatorname{Concat}
\left[
\operatorname{Mean}_{f}(\overline{\mathbf F}),
\operatorname{Max}_{f}(\overline{\mathbf F}),
\operatorname{Std}_{f}(\overline{\mathbf F})
\right]
\in\mathbb R^{3C}. \tag{10}
$$

<!-- END U066 -->

<!-- BEGIN U067 source-lines 193-193 -->

**中文原文**

该向量经线性投影与层归一化后，作为 Fourier-KAN 的输入：

**English**

The vector is passed through a linear projection followed by layer normalisation to form the input to Fourier-KAN:

<!-- END U067 -->

<!-- BEGIN U068 source-lines 195-201 -->

**公式（中英共享） / Shared equation**

$$
\mathbf h^{(0)}
=
\operatorname{LN}_{0}
\left(\mathbf W_{\mathrm p}\mathbf z+\mathbf b_{\mathrm p}\right)
\in\mathbb R^{d_0}, \tag{11}
$$

<!-- END U068 -->

<!-- BEGIN U069 source-lines 203-203 -->

**中文原文**

其中，$\mathbf W_{\mathrm p}$ 和 $\mathbf b_{\mathrm p}$ 为投影层参数，$d_0$ 为投影后的特征维度，$\operatorname{LN}$ 表示层归一化。

**English**

where $\mathbf W_{\mathrm p}$ and $\mathbf b_{\mathrm p}$ are the projection parameters, $d_0$ is the projected feature dimension, and $\operatorname{LN}$ denotes layer normalisation.

<!-- END U069 -->

<!-- BEGIN U070 source-lines 199-199 -->

**中文原文**

本文采用傅里叶基参数化 KAN 的可学习一元边函数（Liu 等，2025；Li 等，2025）。如图 4(b) 所示，第 $\ell$ 层的输出节点 $j$ 将入边函数值求和并加上偏置：

**English**

We use Fourier basis functions to parameterise the learnable univariate edge functions of KAN (Liu et al., 2025; Li et al., 2025). As shown in Fig. 4(b), output node $j$ in layer $\ell$ sums the function values from its incoming edges and adds a bias:

<!-- END U070 -->

<!-- BEGIN U071 source-lines 207-216 -->

**公式（中英共享） / Shared equation**

$$
u_j^{(\ell)}
=
\sum_{i=1}^{d_{\ell-1}}
\phi_{ji}^{(\ell)}
\left(h_i^{(\ell-1)}\right)
+
b_j^{(\ell)},
\qquad j=1,\ldots,d_\ell, \tag{12}
$$

<!-- END U071 -->

<!-- BEGIN U072 source-lines 218-218 -->

**中文原文**

其中，$d_{\ell-1}$ 和 $d_\ell$ 分别为该层的输入维度与输出维度，$\phi_{ji}^{(\ell)}$ 表示从输入节点 $i$ 到输出节点 $j$ 的边函数，$b_j^{(\ell)}$ 为节点偏置。

**English**

where $d_{\ell-1}$ and $d_\ell$ are the input and output dimensions of the layer, respectively, $\phi_{ji}^{(\ell)}$ is the edge function from input node $i$ to output node $j$, and $b_j^{(\ell)}$ is the node bias.

<!-- END U072 -->

<!-- BEGIN U073 source-lines 214-214 -->

**中文原文**

图 4(c) 展示了图 4(b) 中高亮边的傅里叶展开：

**English**

Figure 4(c) shows the Fourier expansion of the highlighted edge in Fig. 4(b):

<!-- END U073 -->

<!-- BEGIN U074 source-lines 222-231 -->

**公式（中英共享） / Shared equation**

$$
\phi_{ji}^{(\ell)}(x)
=
\sum_{k=1}^{K_\ell}
\left[
a_{jik}^{(\ell)}\cos(kx)
+
c_{jik}^{(\ell)}\sin(kx)
\right], \tag{13}
$$

<!-- END U074 -->

<!-- BEGIN U075 source-lines 227-227 -->

**中文原文**

其中，$x$ 为该边接收的标量特征，$K_\ell$ 为第 $\ell$ 层的展开阶数，$k=1,\ldots,K_\ell$ 为固定整数阶次；$a_{jik}^{(\ell)}$ 和 $c_{jik}^{(\ell)}$ 分别为余弦项与正弦项的可学习系数。

**English**

where $x$ is the scalar input to the edge function, and $K_\ell$ is the Fourier expansion order of layer $\ell$. The index $k$ takes the fixed integer values $1,\ldots,K_\ell$. The learnable coefficients $a_{jik}^{(\ell)}$ and $c_{jik}^{(\ell)}$ weight the cosine and sine terms, respectively.

<!-- END U075 -->

<!-- BEGIN U076 source-lines 229-229 -->

**中文原文**

两层 Fourier-KAN 的输出均依次经过层归一化和 Dropout：

**English**

The output of each of the two Fourier-KAN layers undergoes layer normalisation followed by dropout:

<!-- END U076 -->

<!-- BEGIN U077 source-lines 237-246 -->

**公式（中英共享） / Shared equation**

$$
\mathbf h^{(\ell)}
=
\operatorname{Dropout}_{\ell}
\left(
\operatorname{LN}_{\ell}
\left(\mathbf u^{(\ell)}\right)
\right),
\qquad \ell=1,2. \tag{14}
$$

<!-- END U077 -->

<!-- BEGIN U078 source-lines 248-248 -->

**中文原文**

第二层输出 $\mathbf h^{(2)}\in\mathbb R^{d_2}$ 经线性映射和 Sigmoid 函数，得到归一化的 $T_{60}$ 预测值：

**English**

The second-layer output $\mathbf h^{(2)}\in\mathbb R^{d_2}$ is passed through a linear mapping and a sigmoid function to obtain the normalised $T_{60}$ prediction:

<!-- END U078 -->

<!-- BEGIN U079 source-lines 250-259 -->

**公式（中英共享） / Shared equation**

$$
\hat{T}_{60}^{\mathrm{norm}}
=
\sigma\left(
\mathbf w_{\mathrm o}^{\mathsf T}\mathbf h^{(2)}
+
b_{\mathrm o}
\right)
\in(0,1), \tag{15}
$$

<!-- END U079 -->

<!-- BEGIN U080 source-lines 261-261 -->

**中文原文**

其中，$\mathbf w_{\mathrm o}$ 和 $b_{\mathrm o}$ 为输出层参数，$\sigma(\cdot)$ 表示 Sigmoid 函数。

**English**

where $\mathbf w_{\mathrm o}$ and $b_{\mathrm o}$ are the output-layer parameters, and $\sigma(\cdot)$ denotes the sigmoid function.

<!-- END U080 -->

<!-- BEGIN U081 source-lines 263-263 -->

![图 4　混响时间回归分支及 Fourier-KAN 边函数](../figures/ch3/t60_branch_v10.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U081 -->

<!-- BEGIN U082 source-lines 265-265 -->

**中文原文**

**图 4　$T_{60}$ 回归分支及 Fourier-KAN 边函数。** (a) 回归分支总体流程；(b) Fourier-KAN 映射示意图；(c) 单条边函数的傅里叶展开示意图。

**English**

**Figure 4. $T_{60}$ regression branch and Fourier-KAN edge functions.** (a) Overall workflow of the regression branch. (b) Schematic of the Fourier-KAN mapping. (c) Schematic of the Fourier expansion of a single edge function.

<!-- END U082 -->

<!-- BEGIN U083 source-lines 267-267 -->

**中文原文**

### 3.5 去噪解码分支

**English**

### 3.5 Denoising Decoder Branch

<!-- END U083 -->

<!-- BEGIN U084 source-lines 269-269 -->

**中文原文**

去噪解码分支接收共享时频特征 $\mathbf F^{(N)}$，以 §2.1 中无噪混响语音的离散时间形式 $r[n]$ 为重建目标，为共享特征提取网络提供辅助监督。目标波形采用式 (5) 中由含噪输入计算的归一化系数 $c$，得到归一化目标 $\tilde r[n]=c\,r[n]$。对其采用 §3.2 中相同的短时傅里叶变换与功率压缩处理，得到目标压缩复谱 $\mathbf R$；输入压缩复谱仍记为 $\mathbf Y$。

**English**

The denoising decoder branch receives the shared time–frequency features $\mathbf F^{(N)}$ and uses $r[n]$, the discrete-time form of the noise-free reverberant speech defined in Section 2.1, as its reconstruction target, providing auxiliary supervision for the shared feature extraction network. The target waveform is normalised as $\tilde r[n]=c\,r[n]$, using the coefficient $c$ computed from the noisy input in Eq. (5). Applying the same STFT and power-law compression described in Section 3.2 yields the compressed complex target spectrum $\mathbf R$; the compressed complex input spectrum remains denoted by $\mathbf Y$.

<!-- END U084 -->

<!-- BEGIN U085 source-lines 265-265 -->

**中文原文**

该分支采用幅度掩码与复数残差的并行解码结构（Cao 等，2022）。如图 5 所示，两路解码器以独立参数将频率维度由 $F'$ 恢复至 $F$，保持时间帧数 $T$ 不变。上方路径输出单通道实值掩码 $M$，末端采用逐频率参数化的 PReLU；下方路径输出分别对应实部与虚部的双通道残差 $\Delta$，输出层不施加激活函数。两路映射为

**English**

This branch uses parallel magnitude-mask and complex-residual decoding paths (Cao et al., 2022). As shown in Fig. 5, the two decoders have independent parameters and restore the frequency dimension from $F'$ to $F$ while preserving the number of time frames $T$. The upper path outputs a single-channel real-valued mask $M$ and ends with a PReLU activation parameterised separately for each frequency. The lower path outputs a two-channel residual $\Delta$ for the real and imaginary parts, with no output activation. The two mappings are

<!-- END U085 -->

<!-- BEGIN U086 source-lines 273-282 -->

**公式（中英共享） / Shared equation**

$$
M=\mathcal D_{\mathrm{mask}}\!\left(\mathbf F^{(N)}\right),
\qquad
\Delta=\mathcal D_{\mathrm{complex}}\!\left(\mathbf F^{(N)}\right)
=
\begin{bmatrix}
\Delta_{\mathrm{re}}\\
\Delta_{\mathrm{im}}
\end{bmatrix}, \tag{16}
$$

<!-- END U086 -->

<!-- BEGIN U087 source-lines 284-284 -->

**中文原文**

其中，$\mathcal D_{\mathrm{mask}}$ 和 $\mathcal D_{\mathrm{complex}}$ 分别表示掩码解码器与复数残差解码器。

**English**

where $\mathcal D_{\mathrm{mask}}$ and $\mathcal D_{\mathrm{complex}}$ denote the mask decoder and complex-residual decoder, respectively.

<!-- END U087 -->

<!-- BEGIN U088 source-lines 280-280 -->

**中文原文**

如图 5 右侧所示，掩码与输入压缩幅度逐元素相乘，得到 $\hat A=M\odot|\mathbf Y|$。将 $\hat A$ 与输入相位重组为初始复谱，再分别叠加实部与虚部残差：

**English**

As shown on the right of Fig. 5, the mask is multiplied element-wise by the compressed input magnitude to obtain $\hat A=M\odot|\mathbf Y|$. The masked magnitude is combined with the input phase to form an initial complex spectrum, to which the real and imaginary residuals are added, respectively:

<!-- END U088 -->

<!-- BEGIN U089 source-lines 288-299 -->

**公式（中英共享） / Shared equation**

$$
\begin{aligned}
\hat Y_{\mathrm{re}}
&=
\hat A\odot\cos\!\left(\angle\mathbf Y\right)
+\Delta_{\mathrm{re}},\\
\hat Y_{\mathrm{im}}
&=
\hat A\odot\sin\!\left(\angle\mathbf Y\right)
+\Delta_{\mathrm{im}},
\end{aligned} \tag{17}
$$

<!-- END U089 -->

<!-- BEGIN U090 source-lines 295-295 -->

**中文原文**

其中，$\odot$ 表示逐元素乘法，$\angle\mathbf Y$ 为输入相位，预测压缩复谱为 $\hat{\mathbf Y}=\hat Y_{\mathrm{re}}+j\hat Y_{\mathrm{im}}$。

**English**

where $\odot$ denotes element-wise multiplication, $\angle\mathbf Y$ is the input phase, and the predicted compressed complex spectrum is $\hat{\mathbf Y}=\hat Y_{\mathrm{re}}+j\hat Y_{\mathrm{im}}$.

<!-- END U090 -->

<!-- BEGIN U091 source-lines 303-303 -->

**中文原文**

上述乘法与残差相加均在功率压缩后的复谱域进行。对 $\hat{\mathbf Y}$ 的幅度进行功率反压缩，再经逆短时傅里叶变换得到归一化尺度下的去噪混响波形 $\hat r[n]$。预测复谱及波形与相应目标之间的重建误差，通过 §3.6 定义的联合损失参与网络优化。

**English**

Both the multiplication and residual addition are performed in the power-compressed complex spectral domain. The power-law compression of the magnitude of $\hat{\mathbf Y}$ is first inverted. The iSTFT is then applied to obtain the denoised reverberant waveform $\hat r[n]$ on the normalised amplitude scale. Reconstruction errors for the predicted spectrum and waveform, each relative to its corresponding target, contribute to network optimisation through the joint loss defined in Section 3.6.

<!-- END U091 -->

<!-- BEGIN U092 source-lines 305-305 -->

![图 5　去噪解码分支及复谱重组](../figures/ch3/denoise_decoder_v6.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U092 -->

<!-- BEGIN U093 source-lines 307-307 -->

**中文原文**

**图 5　去噪解码分支。** 共享 TSCB 特征分别输入幅度掩码与复数残差解码器，两路输出共同用于重建压缩复谱。

**English**

**Figure 5. Denoising decoder branch.** Shared TSCB features are fed to the magnitude-mask and complex-residual decoders, whose outputs are combined to reconstruct the compressed complex spectrum.

<!-- END U093 -->

<!-- BEGIN U094 source-lines 310-310 -->

**中文原文**

### 3.6 损失函数

**English**

### 3.6 Loss Functions

<!-- END U094 -->

<!-- BEGIN U095 source-lines 312-312 -->

**中文原文**

为匹配式 (15) 中 sigmoid 的输出范围，每个真值 $T_{60}$ 在送入损失前线性映射到 $[0,1]$：

**English**

To match the sigmoid output range in Eq. (15), each ground-truth $T_{60}$ is linearly mapped to $[0,1]$ before the loss is computed:

<!-- END U095 -->

<!-- BEGIN U096 source-lines 314-316 -->

**公式（中英共享） / Shared equation**

$$
T_{60}^{\mathrm{norm}} = \frac{T_{60} - T_{\min}}{T_{\max} - T_{\min}}. \tag{18}
$$

<!-- END U096 -->

<!-- BEGIN U097 source-lines 318-318 -->

**中文原文**

$T_{60}$ 回归损失为 $B$ 条语音小批量上预测与真值归一化 $T_{60}$ 之间的均方误差：

**English**

The $T_{60}$ regression loss is the mean square error between the predicted and ground-truth normalised $T_{60}$ values over a mini-batch of $B$ utterances:

<!-- END U097 -->

<!-- BEGIN U098 source-lines 320-322 -->

**公式（中英共享） / Shared equation**

$$
\mathcal{L}_{T_{60}}(\boldsymbol{\theta}) = \frac{1}{B}\sum_{i=1}^{B}\bigl(\hat{T}_{60,i}^{\mathrm{norm}} - T_{60,i}^{\mathrm{norm}}\bigr)^{2}. \tag{19}
$$

<!-- END U098 -->

<!-- BEGIN U099 source-lines 324-324 -->

**中文原文**

去噪损失结合压缩域实/虚部损失、幅度损失与时域损失：

**English**

The denoising loss combines real/imaginary-part and magnitude losses in the compressed domain with a time-domain loss:

<!-- END U099 -->

<!-- BEGIN U100 source-lines 326-328 -->

**公式（中英共享） / Shared equation**

$$
\mathcal{L}_{\text{den}} = w_{\mathrm{ri}}\,\mathcal{L}_{\mathrm{ri}} + w_{\mathrm{mag}}\,\mathcal{L}_{\mathrm{mag}} + w_{\mathrm{time}}\,\mathcal{L}_{\mathrm{time}}, \tag{20}
$$

<!-- END U100 -->

<!-- BEGIN U101 source-lines 324-324 -->

**中文原文**

其中，$\mathcal{L}_{\mathrm{ri}}$ 为预测压缩复谱 $\hat{\mathbf Y}$ 与目标 $\mathbf R$ 的实部均方误差与虚部均方误差之和，$\mathcal{L}_{\mathrm{mag}}$ 为二者幅度的均方误差；$\mathcal{L}_{\mathrm{time}}$ 为反压缩及 iSTFT 后的去噪波形 $\hat r[n]$ 与归一化目标 $\tilde r[n]$ 之间的平均绝对误差。

**English**

where $\mathcal{L}_{\mathrm{ri}}$ is the sum of the real-part and imaginary-part mean squared errors between the predicted compressed complex spectrum $\hat{\mathbf Y}$ and the target $\mathbf R$, and $\mathcal{L}_{\mathrm{mag}}$ is the mean squared error between their magnitudes. The time-domain loss $\mathcal{L}_{\mathrm{time}}$ is the mean absolute error between the denoised waveform $\hat r[n]$, obtained after inverse compression and the iSTFT, and the normalised target $\tilde r[n]$.

<!-- END U101 -->

<!-- BEGIN U102 source-lines 332-332 -->

**中文原文**

为缓解去噪损失与 $T_{60}$ 损失的数值量级差异，分别以各自的指数移动平均（EMA）进行缩放。令 $q\in\{\mathrm{den},T_{60}\}$ 表示任务，$u$ 表示损失函数的小批量调用序号，则

**English**

To reduce the difference in numerical scale between the denoising and $T_{60}$ losses, each loss is scaled using its own exponential moving average (EMA). Let $q\in\{\mathrm{den},T_{60}\}$ denote the task and $u$ index mini-batch calls to the loss function. Then,

<!-- END U102 -->

<!-- BEGIN U103 source-lines 334-340 -->

**公式（中英共享） / Shared equation**

$$
\begin{aligned}
m_{q,1}&=\operatorname{stopgrad}(\mathcal{L}_{q,1}),\\
m_{q,u}&=\rho\,m_{q,u-1}+(1-\rho)\operatorname{stopgrad}(\mathcal{L}_{q,u}),\; u>1,\\
\mathcal{L}_{q,u}^{*}&=\frac{\mathcal{L}_{q,u}}{m_{q,u}+\varepsilon_{\mathrm{EMA}}},
\end{aligned} \tag{21}
$$

<!-- END U103 -->

<!-- BEGIN U104 source-lines 342-342 -->

**中文原文**

其中，$\rho=0.99$，$\varepsilon_{\mathrm{EMA}}=10^{-8}$，$\operatorname{stopgrad}(\cdot)$ 表示停止梯度。首个批次直接以当前损失初始化 EMA；每次调用均先更新 EMA，再以更新后的值进行归一化，分母不参与反向传播。在实现中，训练与验证共用同一组 EMA 状态，均按小批量更新，并在阶段切换与相邻 epoch 间连续保留；验证阶段不进行反向传播或模型参数更新。

**English**

where $\rho=0.99$, $\varepsilon_{\mathrm{EMA}}=10^{-8}$, and $\operatorname{stopgrad}(\cdot)$ denotes the stop-gradient operation. The EMA is initialised directly with the current loss on the first batch. On every call, the EMA is updated before the loss is normalised by the updated value; no gradients are propagated through the denominator. In the implementation, training and validation share the same EMA states, which are updated per mini-batch in both phases and retained continuously across phase transitions and successive epochs. No backpropagation or model parameter updates are performed during validation.

<!-- END U104 -->

<!-- BEGIN U105 source-lines 344-344 -->

**中文原文**

总损失为

**English**

The total loss is

<!-- END U105 -->

<!-- BEGIN U106 source-lines 346-348 -->

**公式（中英共享） / Shared equation**

$$
\mathcal{L}(\boldsymbol{\theta}) = \mathcal{L}_{\text{den}}^{*}(\boldsymbol{\theta}) + \alpha\,\mathcal{L}_{T_{60}}^{*}(\boldsymbol{\theta}), \tag{22}
$$

<!-- END U106 -->

<!-- BEGIN U107 source-lines 350-350 -->

**中文原文**

其中，$\alpha$ 为 $T_{60}$ 回归损失的权重，$\boldsymbol{\theta}$ 收集共享编码器与 TSCB、Fourier-KAN 头及两个去噪解码器的所有可训练参数。主模型的权重设置见 §4.3。

**English**

where $\alpha$ is the weight of the $T_{60}$ regression loss, and $\boldsymbol{\theta}$ comprises all trainable parameters of the shared encoder and TSCBs, the Fourier-KAN head, and the two denoising decoders. The loss weight used for the main model is given in Section 4.3.

<!-- END U107 -->

<!-- BEGIN U108 source-lines 352-352 -->

**中文原文**

推理时将 sigmoid 输出按式 (18) 的逆映射反归一化，得到最终估计 $\hat{T}_{60}\in[T_{\min}, T_{\max}]$。

**English**

At inference, the sigmoid output is denormalised using the inverse of Eq. (18), yielding the final estimate $\hat{T}_{60}\in[T_{\min}, T_{\max}]$.

<!-- END U108 -->

<!-- BEGIN U109 source-lines 354-354 -->

---

<!-- END U109 -->

<!-- BEGIN U110 source-lines 356-356 -->

**中文原文**

## 4 实验

**English**

## 4 Experiments

<!-- END U110 -->

<!-- BEGIN U111 source-lines 358-358 -->

**中文原文**

### 4.1 数据集

**English**

### 4.1 Datasets

<!-- END U111 -->

<!-- BEGIN U112 source-lines 360-360 -->

**中文原文**

训练和验证的干净语音来自 WSJ0-SI84（Paul 和 Baker，1992），测试语音来自 TIMIT（Garofolo 等，1993）；训练及已见噪声条件使用 DNS-Challenge 2020（Reddy 等，2020）的环境噪声，未见噪声来自 NOISEX-92（Varga 和 Steeneken，1993）。

仿真 RIR 采用 image-source 法生成。实测 RIR 来自 OpenAIR、ACE Challenge 与 OpenSLR28（后者汇集了 RWCP 声场数据库、2014 REVERB Challenge 数据库和 Aachen Impulse Response (AIR) 数据库中的实测 RIR）。所有 RIR 跨来源混合后按房间划分至训练集、验证集与测试集，确保各划分集合之间无共享房间，从而避免房间级 RIR 泄漏。

**English**

Clean speech for training and validation is drawn from WSJ0-SI84 (Paul and Baker, 1992), and test speech is drawn from TIMIT (Garofolo et al., 1993). Environmental noise from DNS-Challenge 2020 (Reddy et al., 2020) is used for training and seen-noise conditions, while unseen noise is drawn from NOISEX-92 (Varga and Steeneken, 1993).

Simulated RIRs are generated using the image-source method. Measured RIRs are drawn from OpenAIR, the ACE Challenge, and OpenSLR28—which aggregates real RIRs from the RWCP sound scene database, the 2014 REVERB Challenge database, and the Aachen Impulse Response (AIR) database. All RIRs are pooled across sources and partitioned by room into the training, validation, and test sets, ensuring that no room is shared across splits and preventing room-level RIR leakage.

<!-- END U112 -->

<!-- BEGIN U113 source-lines 362-362 -->

**中文原文**

实验数据集由 16 kHz 单声道、约 4 秒的含噪混响语音片段组成，$T_{60}$ 覆盖 $[0.1,1.5]$ s。$T_{60}$ 标签采用 [Antsalo 等（2001）](https://aes.org/publications/elibrary/elibrary-page/?id=9992) 的方法从对应 RIR 计算得到，训练与评价均使用由此得到的标量标签。

**English**

The experimental dataset consists of single-channel noisy reverberant speech segments sampled at 16 kHz and lasting approximately 4 s, with $T_{60}$ spanning $[0.1,1.5]$ s. The $T_{60}$ labels are computed from the corresponding RIRs using the method of Antsalo et al. (2001). The resulting scalar labels are used for both training and evaluation.

<!-- END U113 -->

<!-- BEGIN U114 source-lines 364-364 -->

**中文原文**

数据集包含训练集 $40\,000$ 条、验证集 $5\,136$ 条，以及四个各含 $1\,080$ 条的测试集。训练集的 SNR 覆盖 $-5$ 至 $30$ dB，验证集及测试集覆盖 $-5$ 至 $20$ dB，间隔均为 5 dB。

**English**

The dataset contains $40\,000$ training samples, $5\,136$ validation samples, and four test sets of $1\,080$ samples each. The training SNR ranges from $-5$ to $30$ dB, while the validation and test SNRs range from $-5$ to $20$ dB, all in 5 dB steps.

<!-- END U114 -->

<!-- BEGIN U115 source-lines 366-366 -->

**中文原文**

四个测试集由仿真/真实 RIR 与已见/未见噪声交叉组合，构成 $2\times 2$ 的测试设计，如表 1 所示。其中，“已见/未见”指噪声类型是否在训练集中出现。

**English**

The four test sets form a $2\times 2$ design by crossing simulated and measured RIRs with seen and unseen noise, as shown in Table 1. Here, seen and unseen refer to whether the noise type appears in the training set.

<!-- END U115 -->

<!-- BEGIN U116 source-lines 368-368 -->

**中文原文**

**表 1　测试集设计：仿真/真实 RIR 与已见/未见噪声的组合。**

**English**

**Table 1. Test-set design: combinations of simulated and measured RIRs and seen and unseen noise.**

<!-- END U116 -->

<!-- BEGIN U117 source-lines 370-375 -->

**中文原文**

| 测试集 | RIR | 噪声 |
|---|---|---|
| Test 1 | 仿真（image-source 法） | 已见 |
| Test 2 | 真实（实测脉冲响应） | 已见 |
| Test 3 | 仿真（image-source 法） | 未见 |
| Test 4 | 真实（实测脉冲响应） | 未见 |

**English**

| Test set | RIR | Noise |
|---|---|---|
| Test 1 | Simulated (image-source method) | Seen |
| Test 2 | Measured (recorded impulse responses) | Seen |
| Test 3 | Simulated (image-source method) | Unseen |
| Test 4 | Measured (recorded impulse responses) | Unseen |

<!-- END U117 -->

<!-- BEGIN U118 source-lines 377-377 -->

**中文原文**

图 6(a) 展示训练集与验证集合并后的 $T_{60}$ 分布；图 6(b) 将四个测试集的样本按仿真与真实 RIR 分组，展示相应的 $T_{60}$ 分布。

**English**

Figure 6(a) shows the $T_{60}$ distribution of the combined training and validation sets. Figure 6(b) shows the $T_{60}$ distributions of the four test sets grouped by simulated and measured RIRs.

<!-- END U118 -->

<!-- BEGIN U119 source-lines 379-379 -->

![**图 6(a)**　训练集与验证集的 $T_{60}$ 分布（共 45,136 条）](figs/dataset_distribution_train.png)

**中文图示说明：** **图 6(a)**　训练集与验证集的 $T_{60}$ 分布（共 45,136 条）

**English:** Figure 6(a). $T_{60}$ distribution of the combined training and validation sets (45,136 samples in total)

<!-- END U119 -->

<!-- BEGIN U120 source-lines 381-381 -->

![**图 6(b)**　测试集 $T_{60}$ 分布：仿真 RIR（Test 1 + Test 3）与真实 RIR（Test 2 + Test 4），各 2,160 条](figs/dataset_distribution_test.png)

**中文图示说明：** **图 6(b)**　测试集 $T_{60}$ 分布：仿真 RIR（Test 1 + Test 3）与真实 RIR（Test 2 + Test 4），各 2,160 条

**English:** Figure 6(b). Test-set $T_{60}$ distributions: simulated RIRs (Test 1 + Test 3) versus measured RIRs (Test 2 + Test 4), with 2,160 samples each

<!-- END U120 -->

<!-- BEGIN U121 source-lines 383-383 -->

**中文原文**

### 4.2 对比方法与评估指标

**English**

### 4.2 Comparison Methods and Evaluation Metrics

<!-- END U121 -->

<!-- BEGIN U122 source-lines 385-385 -->

**中文原文**

#### 4.2.1 对比方法

**English**

#### 4.2.1 Comparison Methods

<!-- END U122 -->

<!-- BEGIN U123 source-lines 387-387 -->

**中文原文**

本文在第 4.1 节所述的四个测试集上，将所提模型的 $T_{60}$ 估计性能与 BERP、DAMTL 和 noise-aware 方法进行比较。各方法的测试预测按样本标识、$T_{60}$ 真值及名义 SNR 标签配对。

**English**

We compare the $T_{60}$ estimation performance of the proposed model with that of BERP, DAMTL, and the noise-aware method on the four test sets described in Section 4.1. Test predictions are paired by sample identifier, ground-truth $T_{60}$, and nominal SNR label.

<!-- END U123 -->

<!-- BEGIN U124 source-lines 389-389 -->

**中文原文**

BERP（Wang 等，2025）是一种通用的盲房间参数估计框架，通过结合注意力机制与卷积层的共享编码器提取房间特征，并利用独立的参数预测器估计不同房间参数。本文仅评价其 $T_{60}$ 预测，将其作为从含噪混响语音中学习房间特征并进行参数回归的对照方法。

**English**

BERP (Wang et al., 2025) is a general framework for blind room parameter estimation. It extracts room features using a shared encoder that combines attention mechanisms and convolutional layers and uses separate predictors to estimate different room parameters. Only its $T_{60}$ predictions are evaluated here. We use BERP as a baseline that learns room features from noisy reverberant speech for parameter regression.

<!-- END U124 -->

<!-- BEGIN U125 source-lines 391-391 -->

**中文原文**

DAMTL（Zhang 等，2024）以去噪为辅助任务，通过联合学习去噪重建与 $T_{60}$ 估计提高含噪条件下的估计精度。该方法是比较去噪辅助多任务框架的直接参照。

**English**

DAMTL (Zhang et al., 2024) uses denoising as an auxiliary task and jointly learns denoising reconstruction and $T_{60}$ estimation to improve estimation accuracy in noise. It is a direct baseline for comparison with the proposed denoising-aided multi-task framework.

<!-- END U125 -->

<!-- BEGIN U126 source-lines 393-393 -->

**中文原文**

noise-aware 时频掩蔽方法（Zheng 等，2022）采用串行的两阶段处理结构：分离网络先估计无噪混响语音和噪声，估计网络再结合原始含噪幅度谱与两路估计幅度谱预测 $T_{60}$。其训练先预训练分离网络，再联合优化分离网络与估计网络。该方法用于比较串行噪声分离结构与本文共享特征、并行分支结构的表现。

**English**

The noise-aware time–frequency masking method (Zheng et al., 2022) uses a serial two-stage processing architecture. A separation network first estimates the magnitude spectra of noise-free reverberant speech and noise. An estimation network then predicts $T_{60}$ using these two estimates together with the magnitude spectrum of the original noisy speech. The separation network is pretrained first; the separation and estimation networks are then jointly optimised. This method provides a comparison between serial noise separation and our shared-feature, parallel-branch architecture.

<!-- END U126 -->

<!-- BEGIN U127 source-lines 395-395 -->

**中文原文**

单任务 Fourier-KAN 基线保留相同的特征提取网络与回归头，移除去噪分支，仅以归一化 $T_{60}$ 标签的均方误差训练。

**English**

The single-task Fourier-KAN baseline retains the same feature extraction network and regression head but removes the denoising branch. It is trained solely using the mean square error between its predictions and the normalised $T_{60}$ labels.

<!-- END U127 -->

<!-- BEGIN U128 source-lines 397-397 -->

**中文原文**

#### 4.2.2 $T_{60}$ 估计指标

**English**

#### 4.2.2 $T_{60}$ Estimation Metrics

<!-- END U128 -->

<!-- BEGIN U129 source-lines 399-399 -->

**中文原文**

**均方根误差（RMSE）。** RMSE 衡量 $T_{60}$ 估计值与真值之间的总体误差，对较大偏差赋予更高的惩罚，其定义为

**English**

**Root mean squared error (RMSE).** RMSE measures the overall discrepancy between estimated and ground-truth $T_{60}$ values, penalising larger deviations more heavily. It is defined as

<!-- END U129 -->

<!-- BEGIN U130 source-lines 401-403 -->

**公式（中英共享） / Shared equation**

$$
\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(\hat{T}_{60,i}-T_{60,i})^{2}}, \tag{23}
$$

<!-- END U130 -->

<!-- BEGIN U131 source-lines 405-405 -->

**中文原文**

其中，$N$ 为样本数，$\hat{T}_{60,i}$ 和 $T_{60,i}$ 分别为第 $i$ 个样本的估计值与真值。

**English**

where $N$ is the number of samples, and $\hat{T}_{60,i}$ and $T_{60,i}$ are the estimated and ground-truth values for sample $i$, respectively.

<!-- END U131 -->

<!-- BEGIN U132 source-lines 407-407 -->

**中文原文**

**平均绝对误差（MAE）。** MAE 表示测试样本上估计值与真值的平均绝对偏差，定义为

**English**

**Mean absolute error (MAE).** MAE is the mean absolute deviation between estimated and ground-truth values over the test samples:

<!-- END U132 -->

<!-- BEGIN U133 source-lines 409-411 -->

**公式（中英共享） / Shared equation**

$$
\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|\hat{T}_{60,i}-T_{60,i}|. \tag{24}
$$

<!-- END U133 -->

<!-- BEGIN U134 source-lines 413-413 -->

**中文原文**

RMSE 和 MAE 均以毫秒报告，数值越小表示估计误差越小。

**English**

Both RMSE and MAE are reported in milliseconds; lower values indicate smaller estimation errors.

<!-- END U134 -->

<!-- BEGIN U135 source-lines 415-415 -->

**中文原文**

**Pearson 相关系数（PCC）。** PCC 衡量估计值与真值的线性相关程度，作为误差指标的补充。其取值范围为 $[-1,1]$，越接近 1 表示正线性相关程度越高，计算式为

**English**

**Pearson correlation coefficient (PCC).** PCC measures the linear correlation between estimated and ground-truth values and complements the error metrics. It ranges over $[-1,1]$, with values closer to 1 indicating a stronger positive linear correlation. It is calculated as

<!-- END U135 -->

<!-- BEGIN U136 source-lines 417-419 -->

**公式（中英共享） / Shared equation**

$$
r=\frac{\sum_{i=1}^{N}(\hat{T}_{60,i}-\bar{\hat{T}}_{60})(T_{60,i}-\bar{T}_{60})}{\sqrt{\sum_{i=1}^{N}(\hat{T}_{60,i}-\bar{\hat{T}}_{60})^{2}}\sqrt{\sum_{i=1}^{N}(T_{60,i}-\bar{T}_{60})^{2}}}, \tag{25}
$$

<!-- END U136 -->

<!-- BEGIN U137 source-lines 421-421 -->

**中文原文**

其中，$\bar{\hat{T}}_{60}$ 和 $\bar{T}_{60}$ 分别为估计值与真值的样本均值。

**English**

where $\bar{\hat{T}}_{60}$ and $\bar{T}_{60}$ are the sample means of the estimated and ground-truth values, respectively.

<!-- END U137 -->

<!-- BEGIN U138 source-lines 423-423 -->

**中文原文**

**决定系数（$R^{2}$）。** $R^{2}$ 以真实值的样本均值为预测基准，评价模型的拟合表现，越接近 1 表示拟合越好，定义为

**English**

**Coefficient of determination ($R^{2}$).** Using the sample mean of the ground-truth values as the reference predictor, $R^{2}$ evaluates the model's fit. Values closer to 1 indicate a better fit. It is defined as

<!-- END U138 -->

<!-- BEGIN U139 source-lines 425-427 -->

**公式（中英共享） / Shared equation**

$$
R^{2}=1-\frac{\sum_{i=1}^{N}(\hat{T}_{60,i}-T_{60,i})^{2}}{\sum_{i=1}^{N}(T_{60,i}-\bar{T}_{60})^{2}}. \tag{26}
$$

<!-- END U139 -->

<!-- BEGIN U140 source-lines 429-429 -->

**中文原文**

主对比结果在各测试集上分别计算后取算术平均，并进一步按 SNR 和 $T_{60}$ 分组分析 RMSE。

**English**

For the main comparison, metrics are calculated separately on each test set and then averaged arithmetically. RMSE is further analysed by SNR and by $T_{60}$ interval.

<!-- END U140 -->

<!-- BEGIN U141 source-lines 431-431 -->

**中文原文**

#### 4.2.3 去噪质量指标

**English**

#### 4.2.3 Denoising Quality Metrics

<!-- END U141 -->

<!-- BEGIN U142 source-lines 433-433 -->

**中文原文**

采用三项常用客观指标评价去噪语音的质量。宽带 PESQ（ITU-T P.862.2）用于评价感知语音质量，STOI（[Taal 等，2011](https://doi.org/10.1109/TASL.2011.2114881)）用于评价语音可懂度，尺度不变信号失真比 SI-SDR（Le Roux 等，2019）用于评价信号重建保真度，以 dB 为单位。三项指标均为数值越高表示性能越好。

**English**

Three commonly used objective metrics evaluate the quality of the denoised speech. Wideband PESQ (ITU-T P.862.2) (ITU-T, 2007) evaluates perceptual speech quality. STOI (Taal et al., 2011) evaluates speech intelligibility. The scale-invariant signal-to-distortion ratio (SI-SDR) (Le Roux et al., 2019) evaluates signal reconstruction fidelity and is reported in dB. Higher values indicate better performance for all three metrics.

<!-- END U142 -->

<!-- BEGIN U143 source-lines 435-435 -->

**中文原文**

所有指标均以无噪混响语音为参考，分别对含噪输入和去噪输出计算，提升量为输出指标与输入指标之差。

**English**

All metrics use noise-free reverberant speech as the reference and are calculated for both the noisy input and denoised output. For each metric, the improvement is defined as the output value minus the input value.

<!-- END U143 -->

<!-- BEGIN U144 source-lines 437-437 -->

**中文原文**

### 4.3 模型与训练设置

**English**

### 4.3 Model and Training Settings

<!-- END U144 -->

<!-- BEGIN U145 source-lines 439-439 -->

**中文原文**

语音输入采用 16 kHz 单声道、4 s 的片段，每条语音包含 $L=64\,000$ 个样本。STFT 使用 Hamming 窗并采用居中处理，窗长与 FFT 点数均为 400，帧移为 100 个样本；能量归一化的稳定项为 $\varepsilon=10^{-8}$，幅度压缩指数为 $\gamma=0.3$，训练与推理采用相同的归一化与幅度压缩处理。由此得到 $T=641$ 帧、$F=201$ 个频点，编码器输出的频率维长度为 $F'=101$。

**English**

Speech inputs are single-channel, 4 s segments sampled at 16 kHz, with $L=64\,000$ samples per utterance. We compute a centred STFT using a 400-sample Hamming window, a 400-point FFT, and a hop size of 100 samples. The stabilising constant for energy normalisation is $\varepsilon=10^{-8}$, and the magnitude compression exponent is $\gamma=0.3$. The same normalisation and magnitude compression are used for training and inference. This gives $T=641$ frames and $F=201$ frequency bins, with an encoder output frequency dimension of $F'=101$.

<!-- END U145 -->

<!-- BEGIN U146 source-lines 439-441 -->

**中文原文**

表 2 汇总了 DACT-KAN 的主要结构配置及输入、输出维度。$B$ 和 $T$ 分别表示批次大小和时间帧数，四维特征按批次、通道、时间和频率排列。

卷积参数依次为核大小、步长和输出通道数，二维参数按时间、频率顺序排列。子像素上采样项列出核大小和频率上采样倍数 $r$，卷积步长为 $(1,1)$；线性层与 Fourier-KAN 项的首值为输出维度。IN 和 LN 分别表示实例归一化与层归一化。

**English**

Table 2 summarises the main architectural settings and input and output dimensions of DACT-KAN. $B$ and $T$ denote batch size and frame count, respectively. Four-dimensional features follow batch, channel, time and frequency order.

Convolution entries list kernel size, stride and output channels, with time preceding frequency in two-dimensional parameters. Sub-pixel entries list kernel size and frequency upsampling factor $r$, with a convolution stride of $(1,1)$. The first value in Linear and Fourier-KAN entries denotes the output dimension. IN and LN denote instance and layer normalisation, respectively.

<!-- END U146 -->

<!-- BEGIN U147 source-lines 443-443 -->

**中文原文**

**表 2　DACT-KAN 的网络结构与配置**

**English**

**Table 2. Architecture and configuration of DACT-KAN.**

<!-- END U147 -->

<!-- BEGIN U148 source-lines 445-471 -->

**中文原文**

| 模块 | 层 | 输入维度 | 超参数 | 输出维度 |
|---|---|---|---|---|
| 编码器 | 卷积块 | $B\times3\times T\times201$ | $1\times1,(1,1),64$ | $B\times64\times T\times201$ |
|  | 膨胀稠密块 | $B\times64\times T\times201$ | $2\times3,(1,1),64$ | $B\times64\times T\times201$ |
|  | 卷积块 | $B\times64\times T\times201$ | $1\times3,(1,2),64$ | $B\times64\times T\times101$ |
| TSCB $\times2$ | 维度重排 | $B\times64\times T\times101$ | --- | $101B\times T\times64$ |
|  | 时间 Conformer | $101B\times T\times64$ | --- | $101B\times T\times64$ |
|  | 维度重排 | $101B\times T\times64$ | --- | $BT\times101\times64$ |
|  | 频率 Conformer | $BT\times101\times64$ | --- | $BT\times101\times64$ |
|  | 维度重排 | $BT\times101\times64$ | --- | $B\times64\times T\times101$ |
| $T_{60}$ 回归 | 时间平均 | $B\times64\times T\times101$ | 沿 $T$ 取均值 | $B\times64\times101$ |
|  | 多统计量池化 | $B\times64\times101$ | 均值/最大值/标准差；拼接 | $B\times192$ |
|  | 线性层 + LN | $B\times192$ | $64$ | $B\times64$ |
|  | Fourier-KAN 1 | $B\times64$ | $32,\ K_1=16$ | $B\times32$ |
|  | Fourier-KAN 2 | $B\times32$ | $16,\ K_2=8$ | $B\times16$ |
|  | 线性层 + Sigmoid | $B\times16$ | $1$（归一化） | $B\times1$ |
| 掩码解码器 | 膨胀稠密块 | $B\times64\times T\times101$ | $2\times3,(1,1),64$ | $B\times64\times T\times101$ |
|  | 子像素上采样 | $B\times64\times T\times101$ | $1\times3;\ r=2$ | $B\times64\times T\times202$ |
|  | 卷积块 | $B\times64\times T\times202$ | $1\times2,(1,1),1$ | $B\times1\times T\times201$ |
|  | 二维卷积 | $B\times1\times T\times201$ | $1\times1,(1,1),1$ | $B\times1\times T\times201$ |
|  | 逐频率 PReLU | $B\times1\times T\times201$ | $201$ 个斜率 | $B\times1\times T\times201$ |
| 复数解码器 | 膨胀稠密块 | $B\times64\times T\times101$ | $2\times3,(1,1),64$ | $B\times64\times T\times101$ |
|  | 子像素上采样 | $B\times64\times T\times101$ | $1\times3;\ r=2$ | $B\times64\times T\times202$ |
|  | IN + PReLU | $B\times64\times T\times202$ | --- | $B\times64\times T\times202$ |
|  | 二维卷积 | $B\times64\times T\times202$ | $1\times2,(1,1),2$ | $B\times2\times T\times201$ |

各膨胀稠密块包含四层卷积，时间膨胀率依次为 1、2、4、8；所列尺寸对应整个块的输入与输出。

**English**

| Module | Layer | Input size | Hyperparameters | Output size |
|---|---|---|---|---|
| Encoder | Conv. block | $B\times3\times T\times201$ | $1\times1,(1,1),64$ | $B\times64\times T\times201$ |
|  | Dil. Dense | $B\times64\times T\times201$ | $2\times3,(1,1),64$ | $B\times64\times T\times201$ |
|  | Conv. block | $B\times64\times T\times201$ | $1\times3,(1,2),64$ | $B\times64\times T\times101$ |
| TSCB $\times2$ | Reshape | $B\times64\times T\times101$ | --- | $101B\times T\times64$ |
|  | Time-Conf. | $101B\times T\times64$ | --- | $101B\times T\times64$ |
|  | Reshape | $101B\times T\times64$ | --- | $BT\times101\times64$ |
|  | Freq.-Conf. | $BT\times101\times64$ | --- | $BT\times101\times64$ |
|  | Reshape | $BT\times101\times64$ | --- | $B\times64\times T\times101$ |
| $T_{60}$ Reg. | Time avg. | $B\times64\times T\times101$ | Mean over $T$ | $B\times64\times101$ |
|  | Multi-stat. pool. | $B\times64\times101$ | Mean/max/std; concat. | $B\times192$ |
|  | Linear + LN | $B\times192$ | $64$ | $B\times64$ |
|  | Fourier-KAN 1 | $B\times64$ | $32,\ K_1=16$ | $B\times32$ |
|  | Fourier-KAN 2 | $B\times32$ | $16,\ K_2=8$ | $B\times16$ |
|  | Linear + Sigmoid | $B\times16$ | $1$ (normalised) | $B\times1$ |
| Mask Dec. | Dil. Dense | $B\times64\times T\times101$ | $2\times3,(1,1),64$ | $B\times64\times T\times101$ |
|  | Sub-pixel | $B\times64\times T\times101$ | $1\times3;\ r=2$ | $B\times64\times T\times202$ |
|  | Conv. block | $B\times64\times T\times202$ | $1\times2,(1,1),1$ | $B\times1\times T\times201$ |
|  | 2D-Conv. | $B\times1\times T\times201$ | $1\times1,(1,1),1$ | $B\times1\times T\times201$ |
|  | Freq.-PReLU | $B\times1\times T\times201$ | $201$ slopes | $B\times1\times T\times201$ |
| Complex Dec. | Dil. Dense | $B\times64\times T\times101$ | $2\times3,(1,1),64$ | $B\times64\times T\times101$ |
|  | Sub-pixel | $B\times64\times T\times101$ | $1\times3;\ r=2$ | $B\times64\times T\times202$ |
|  | IN + PReLU | $B\times64\times T\times202$ | --- | $B\times64\times T\times202$ |
|  | 2D-Conv. | $B\times64\times T\times202$ | $1\times2,(1,1),2$ | $B\times2\times T\times201$ |

Dil. Dense denotes a four-layer dilated dense block with temporal dilation rates of 1, 2, 4 and 8; the listed sizes refer to the block input and output.

<!-- END U148 -->

<!-- BEGIN U149 source-lines 473-475 -->

**中文原文**

时间与频率 Conformer 均采用 64 维特征、4 个注意力头、前馈扩展因子 4 和大小为 31 的一维深度卷积核。Conformer 注意力与前馈模块的 dropout 概率为 0.2，每层 Fourier-KAN 后的 dropout 概率为 0.1。

Fourier-KAN 各层的正弦和余弦系数采用零均值高斯初始化，标准差为 $1/\sqrt{d_{\ell-1}K_\ell}$，输出偏置初始化为零。去噪损失子权重为 $(w_{\mathrm{ri}},w_{\mathrm{mag}},w_{\mathrm{time}})=(0.1,0.9,0.2)$，主模型的 $T_{60}$ 损失权重设为 $\alpha=0.05$。

**English**

Both the temporal and frequency Conformers use a feature dimension of 64, four attention heads, a feed-forward expansion factor of 4, and a depthwise one-dimensional convolution kernel size of 31. The dropout rate is 0.2 in the Conformer attention and feed-forward modules and 0.1 after each Fourier-KAN layer.

The sine and cosine coefficients in each Fourier-KAN layer are initialised from a zero-mean Gaussian distribution with standard deviation $1/\sqrt{d_{\ell-1}K_\ell}$, and the output biases are initialised to zero. The denoising loss component weights are $(w_{\mathrm{ri}},w_{\mathrm{mag}},w_{\mathrm{time}})=(0.1,0.9,0.2)$, and the $T_{60}$ loss weight is set to $\alpha=0.05$ for the main model.

<!-- END U149 -->

<!-- BEGIN U150 source-lines 460-460 -->

**中文原文**

主模型的随机种子设为 42，采用 4 张 GPU、全局批大小 16。本文模型及内部消融采用 AdamW 优化器（学习率 $5\times10^{-4}$、权重衰减 $10^{-5}$），梯度裁剪 $5.0$，混合精度训练，最多 100 个 epoch。以验证集归一化 $T_{60}$ 均方误差作为检查点保存和早停的依据；仅当该误差较已保存检查点下降超过 $10^{-4}$ 时更新检查点，连续 15 个 epoch 未满足该条件则停止训练。学习率采用 ReduceLROnPlateau 调度，衰减因子为 0.5。

**English**

The main model is trained with a random seed of 42 on four GPUs, using a global batch size of 16. The proposed model and internal ablations use AdamW with a learning rate of $5\times10^{-4}$ and weight decay of $10^{-5}$. Training uses gradient clipping at $5.0$ and mixed precision, with a maximum of 100 epochs. Checkpoint saving and early stopping are based on the validation mean square error of normalised $T_{60}$. A checkpoint is updated only when this error decreases by more than $10^{-4}$ compared with the error at the saved checkpoint. Training stops after 15 consecutive epochs without an improvement that meets this criterion. The learning rate is scheduled using ReduceLROnPlateau with a decay factor of 0.5.

<!-- END U150 -->

<!-- BEGIN U151 source-lines 462-462 -->

---

<!-- END U151 -->

<!-- BEGIN U152 source-lines 464-464 -->

**中文原文**

## 5 结果与讨论

**English**

## 5 Results and Discussion

<!-- END U152 -->

<!-- BEGIN U153 source-lines 466-466 -->

**中文原文**

### 5.1 $T_{60}$ 估计结果对比

**English**

### 5.1 Comparison of $T_{60}$ Estimation Results

<!-- END U153 -->

<!-- BEGIN U154 source-lines 468-468 -->

**中文原文**

表 3 汇总了各方法在四个测试集上的 $T_{60}$ 估计结果及四集均值。所提模型在四个测试集上均取得最低的 RMSE 和 MAE，以及最高的 PCC 和 $R^{2}$。其四集平均 RMSE 为 92.32 ms，相比单任务 Fourier-KAN 基线的 111.45 ms 降低 17.2%。

**English**

Table 3 summarises the $T_{60}$ estimation results for each method on the four test sets and the averages across these sets. The proposed model achieves the lowest RMSE and MAE and the highest PCC and $R^{2}$ on all four test sets. Its average RMSE across the four test sets is 92.32 ms, 17.2% lower than that of the single-task Fourier-KAN baseline (111.45 ms).

<!-- END U154 -->

<!-- BEGIN U155 source-lines 470-470 -->

**中文原文**

**表 3　四个测试集及其平均结果。RMSE/MAE 单位为 ms；四集均值为各测试集指标的算术平均。各组各指标最优值加粗。**

**English**

**Table 3. Results on the four test sets and their averages. RMSE and MAE are in ms; the four-set averages are arithmetic means of the metrics calculated on each test set. The best value of each metric in each group is in bold.**

<!-- END U155 -->

<!-- BEGIN U156 source-lines 472-498 -->

**中文原文**

| 测试集 | 方法 | RMSE ↓ | MAE ↓ | PCC ↑ | R² ↑ |
|---|---|---:|---:|---:|---:|
| **Test 1** · 仿真／已见 | BERP | 148.22 | 91.70 | 0.9028 | 0.8104 |
|  | DAMTL | 140.08 | 85.95 | 0.9125 | 0.8307 |
|  | noise-aware | 128.80 | 83.87 | 0.9260 | 0.8569 |
|  | 单任务 Fourier-KAN | 108.41 | 66.99 | 0.9484 | 0.8986 |
|  | **Ours** | **88.79** | **51.78** | **0.9660** | **0.9320** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **Test 2** · 真实／已见 | BERP | 158.33 | 95.05 | 0.8909 | 0.7839 |
|  | DAMTL | 154.20 | 94.49 | 0.8934 | 0.7950 |
|  | noise-aware | 145.44 | 86.16 | 0.9046 | 0.8177 |
|  | 单任务 Fourier-KAN | 122.46 | 74.95 | 0.9337 | 0.8707 |
|  | **Ours** | **96.96** | **58.35** | **0.9593** | **0.9190** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **Test 3** · 仿真／未见 | BERP | 137.53 | 86.46 | 0.9176 | 0.8374 |
|  | DAMTL | 136.12 | 85.57 | 0.9179 | 0.8408 |
|  | noise-aware | 129.50 | 80.85 | 0.9255 | 0.8559 |
|  | 单任务 Fourier-KAN | 105.76 | 67.14 | 0.9517 | 0.9039 |
|  | **Ours** | **88.58** | **54.78** | **0.9669** | **0.9326** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **Test 4** · 真实／未见 | BERP | 144.71 | 89.58 | 0.9069 | 0.8169 |
|  | DAMTL | 125.38 | 78.27 | 0.9299 | 0.8625 |
|  | noise-aware | 130.92 | 78.65 | 0.9223 | 0.8501 |
|  | 单任务 Fourier-KAN | 109.16 | 67.57 | 0.9469 | 0.8958 |
|  | **Ours** | **94.95** | **55.42** | **0.9599** | **0.9212** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **四集均值** | BERP | 147.20 | 90.70 | 0.9046 | 0.8122 |
|  | DAMTL | 138.94 | 86.07 | 0.9134 | 0.8323 |
|  | noise-aware | 133.66 | 82.38 | 0.9196 | 0.8451 |
|  | 单任务 Fourier-KAN | 111.45 | 69.16 | 0.9452 | 0.8923 |
|  | **Ours** | **92.32** | **55.08** | **0.9630** | **0.9262** |

**English**

| Test set | Method | RMSE ↓ | MAE ↓ | PCC ↑ | R² ↑ |
|---|---|---:|---:|---:|---:|
| **Test 1** · Simulated/seen | BERP | 148.22 | 91.70 | 0.9028 | 0.8104 |
|  | DAMTL | 140.08 | 85.95 | 0.9125 | 0.8307 |
|  | noise-aware | 128.80 | 83.87 | 0.9260 | 0.8569 |
|  | Single-task Fourier-KAN | 108.41 | 66.99 | 0.9484 | 0.8986 |
|  | **Ours** | **88.79** | **51.78** | **0.9660** | **0.9320** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **Test 2** · Measured/seen | BERP | 158.33 | 95.05 | 0.8909 | 0.7839 |
|  | DAMTL | 154.20 | 94.49 | 0.8934 | 0.7950 |
|  | noise-aware | 145.44 | 86.16 | 0.9046 | 0.8177 |
|  | Single-task Fourier-KAN | 122.46 | 74.95 | 0.9337 | 0.8707 |
|  | **Ours** | **96.96** | **58.35** | **0.9593** | **0.9190** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **Test 3** · Simulated/unseen | BERP | 137.53 | 86.46 | 0.9176 | 0.8374 |
|  | DAMTL | 136.12 | 85.57 | 0.9179 | 0.8408 |
|  | noise-aware | 129.50 | 80.85 | 0.9255 | 0.8559 |
|  | Single-task Fourier-KAN | 105.76 | 67.14 | 0.9517 | 0.9039 |
|  | **Ours** | **88.58** | **54.78** | **0.9669** | **0.9326** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **Test 4** · Measured/unseen | BERP | 144.71 | 89.58 | 0.9069 | 0.8169 |
|  | DAMTL | 125.38 | 78.27 | 0.9299 | 0.8625 |
|  | noise-aware | 130.92 | 78.65 | 0.9223 | 0.8501 |
|  | Single-task Fourier-KAN | 109.16 | 67.57 | 0.9469 | 0.8958 |
|  | **Ours** | **94.95** | **55.42** | **0.9599** | **0.9212** |
| <hr> | <hr> | <hr> | <hr> | <hr> | <hr> |
| **Four-set average** | BERP | 147.20 | 90.70 | 0.9046 | 0.8122 |
|  | DAMTL | 138.94 | 86.07 | 0.9134 | 0.8323 |
|  | noise-aware | 133.66 | 82.38 | 0.9196 | 0.8451 |
|  | Single-task Fourier-KAN | 111.45 | 69.16 | 0.9452 | 0.8923 |
|  | **Ours** | **92.32** | **55.08** | **0.9630** | **0.9262** |

<!-- END U156 -->

<!-- BEGIN U158 source-lines 502-502 -->

**中文原文**

### 5.2 信噪比对估计精度的影响

**English**

### 5.2 Effect of SNR on Estimation Accuracy

<!-- END U158 -->

<!-- BEGIN U159 source-lines 504-504 -->

**中文原文**

图 7 比较了各方法在四个测试集、六种 SNR 条件下的估计性能。总体而言，随着 SNR 提高，各方法的 RMSE 呈下降趋势，表明噪声水平是影响 $T_{60}$ 估计精度的重要因素。

**English**

Figure 7 compares the estimation performance of the methods under six SNR conditions on the four test sets. Overall, RMSE tends to decrease as SNR increases, indicating that noise level is an important factor affecting $T_{60}$ estimation accuracy.

<!-- END U159 -->

<!-- BEGIN U160 source-lines 506-506 -->

**中文原文**

本文方法在大多数 SNR 条件下取得最低 RMSE，且在低 SNR 下的优势较为突出。在 −5 dB 条件下，相比各测试集中表现最好的对比方法，本文方法的 RMSE 降低约 26.5%–41.3%。随着 SNR 提高，本文方法与部分对比方法的差距缩小，例如在图 7(a) 的 20 dB 条件下，本文方法与 noise-aware 的 RMSE 分别为 78.41 ms 和 78.29 ms，表现接近。这些结果表明，本文模型的优势主要体现在噪声较强的条件下。

**English**

The proposed method achieves the lowest RMSE under most SNR conditions, with a more pronounced advantage at low SNRs. At −5 dB, it reduces RMSE by approximately 26.5%–41.3% relative to the best-performing comparison method on each test set. As SNR increases, the gap between the proposed method and some comparison methods narrows. For example, at 20 dB in Fig. 7(a), the proposed method and noise-aware achieve similar RMSEs of 78.41 ms and 78.29 ms, respectively. These results indicate that the model's advantage is mainly observed at lower SNRs.

<!-- END U160 -->

<!-- BEGIN U161 source-lines 508-508 -->

**中文原文**

如图 7(c)、(d) 所示，在未见噪声条件下，本文方法在各 SNR 条件下均取得最低 RMSE，表明其相对于对比方法的优势能够延续至未见噪声场景。

**English**

As shown in Fig. 7(c) and (d), the proposed method achieves the lowest RMSE at every tested SNR under unseen-noise conditions, indicating that its advantage over the comparison methods extends to unseen-noise scenarios.

<!-- END U161 -->

<!-- BEGIN U162 source-lines 510-510 -->

![图 7　四个测试集上不同 SNR 条件下的 RMSE](figs/ch5_curves/snr_test1_4_six_points_v3.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U162 -->

<!-- BEGIN U163 source-lines 512-512 -->

**中文原文**

**图 7　信噪比对估计精度的影响。** (a) Test 1：仿真 RIR、已见噪声；(b) Test 2：真实 RIR、已见噪声；(c) Test 3：仿真 RIR、未见噪声；(d) Test 4：真实 RIR、未见噪声。SNR 分别为 −5、0、5、10、15 和 20 dB，各点为相应测试集内该 SNR 下 180 条样本的 RMSE。

**English**

**Figure 7. Effect of SNR on estimation accuracy.** (a) Test 1: simulated RIRs and seen noise. (b) Test 2: measured RIRs and seen noise. (c) Test 3: simulated RIRs and unseen noise. (d) Test 4: measured RIRs and unseen noise. The SNRs are −5, 0, 5, 10, 15, and 20 dB. Each point is the RMSE over the 180 samples at that SNR in the corresponding test set.

<!-- END U163 -->

<!-- BEGIN U164 source-lines 514-514 -->

**中文原文**

### 5.3 混响时间对估计精度的影响

**English**

### 5.3 Effect of Reverberation Time on Estimation Accuracy

<!-- END U164 -->

<!-- BEGIN U165 source-lines 531-531 -->

**中文原文**

图 8 比较了各方法在不同 $T_{60}$ 真值区间内的估计误差。本文方法在四个测试集的大多数分组中取得低于 BERP、DAMTL 和 noise-aware 的 RMSE。

**English**

Figure 8 compares estimation errors across intervals of ground-truth $T_{60}$. The proposed method achieves lower RMSE than BERP, DAMTL, and noise-aware in most intervals across the four test sets.

<!-- END U165 -->

<!-- BEGIN U166 source-lines 533-533 -->

**中文原文**

长混响条件下的绝对估计误差仍然较大。本文方法在 $[0.1,0.4)$ s 区间的 RMSE 为 57.1–76.0 ms，在 $[1.3,1.5]$ s 区间增至 205.9–302.5 ms；三种对比方法也在长混响区间表现出较高的误差。因此，本文方法虽然在多数分组中降低了 RMSE，但长、短混响条件之间的精度差距仍然存在。

**English**

Absolute estimation errors remain large under long-reverberation conditions. For the proposed method, RMSE ranges from 57.1 to 76.0 ms in the $[0.1,0.4)$ s interval and increases to 205.9–302.5 ms in the $[1.3,1.5]$ s interval. The three comparison methods also exhibit higher errors in the long-reverberation intervals. Thus, although the proposed method reduces RMSE in most intervals, an accuracy gap remains between long- and short-reverberation conditions.

<!-- END U166 -->

<!-- BEGIN U167 source-lines 535-535 -->

**中文原文**

按已见与未见噪声分别比较，在 $[1.0,1.3)$ s 和 $[1.3,1.5]$ s 两个区间，四种方法在实测 RIR 测试集上的 RMSE 均高于相应仿真 RIR 测试集。以本文方法为例，在 $[1.3,1.5]$ s 区间，仿真 RIR 测试集 Test 1 和 Test 3 的 RMSE 分别为 258.0 ms 和 205.9 ms，均低于对应的实测 RIR 结果。而在 $[0.1,1.0)$ s 的三个区间，两类 RIR 之间的误差高低关系随方法和测试条件变化。

**English**

Under both seen- and unseen-noise conditions, all four methods have higher RMSE on the measured-RIR test sets than on the corresponding simulated-RIR test sets in the $[1.0,1.3)$ s and $[1.3,1.5]$ s intervals. For example, in the latter interval, the proposed method has RMSEs of 258.0 ms on Test 1 and 205.9 ms on Test 3, both lower than the corresponding measured-RIR results. In the three intervals spanning $[0.1,1.0)$ s, however, the ordering between simulated and measured RIRs varies across methods and test conditions.

<!-- END U167 -->

<!-- BEGIN U168 source-lines 522-522 -->

![图 8　四个测试集上不同混响时间区间的 RMSE](figs/ch5_curves/t60_test1_4_v4.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U168 -->

<!-- BEGIN U169 source-lines 524-524 -->

**中文原文**

**图 8　混响时间对估计精度的影响。** 子图 (a)–(d) 的测试场景与图 7 一致。按真实 $T_{60}$ 分为 $[0.1,0.4)$、$[0.4,0.7)$、$[0.7,1.0)$、$[1.0,1.3)$ 和 $[1.3,1.5]$ s 五个区间，各点为相应测试集内该区间样本的 RMSE。

**English**

**Figure 8. Effect of reverberation time on estimation accuracy.** The test scenarios in panels (a)–(d) are the same as those in Fig. 7. Samples are grouped by ground-truth $T_{60}$ into five intervals: $[0.1,0.4)$, $[0.4,0.7)$, $[0.7,1.0)$, $[1.0,1.3)$, and $[1.3,1.5]$ s. Each point is the RMSE over the samples in that interval in the corresponding test set.

<!-- END U169 -->

<!-- BEGIN U190 source-lines 541-541 -->

**中文原文**

### 5.4 房间案例分析

**English**

### 5.4 Case Study

<!-- END U190 -->

<!-- BEGIN U191 source-lines 543-543 -->

**中文原文**

为考察固定 RIR 条件下的估计误差分布，选取三个仿真 RIR 和三个实测 RIR 案例，分别覆盖较短、中等与较长混响，案例信息见表 4。每个案例固定一条 RIR，保留其对应的全部现有配对测试样本，共 84 条含噪混响样本，比较本文方法与 BERP、DAMTL 和 noise-aware。误差定义为估计值减去参考值，正值表示高估，负值表示低估。

**English**

To examine estimation error distributions for individual RIRs, we select three simulated and three measured RIR cases spanning shorter, intermediate, and longer reverberation times. The cases are listed in Table 4. Each case uses one fixed RIR and all its available paired test samples, giving 84 noisy reverberant samples in total. We compare the proposed method with BERP, DAMTL, and noise-aware. Error is defined as the estimate minus the reference value, so positive and negative errors indicate overestimation and underestimation, respectively.

<!-- END U191 -->

<!-- BEGIN U192 source-lines 545-545 -->

**中文原文**

**表 4　所选案例的 RIR 与样本信息**

**English**

**Table 4. RIR and sample information for the selected cases.**

<!-- END U192 -->

<!-- BEGIN U193 source-lines 547-554 -->

**中文原文**

| 编号 | RIR 类型 | 来源及场景 | 参考 $T_{60}$（s） | 样本数 |
|---|---|---|---:|---:|
| Room 1 | 仿真 | simulated RIR | 0.207 | 15 |
| Room 2 | 仿真 | simulated RIR | 0.673 | 11 |
| Room 3 | 仿真 | simulated RIR | 1.372 | 16 |
| Room 4 | 实测 | AIR，会议室 | 0.303 | 13 |
| Room 5 | 实测 | RWCP，会议室测量组 | 0.638 | 18 |
| Room 6 | 实测 | AIR，楼梯间 | 1.133 | 11 |

**English**

| Room | RIR type | Source and scene | Reference $T_{60}$ (s) | Samples |
|---|---|---|---:|---:|
| Room 1 | Simulated | simulated RIR | 0.207 | 15 |
| Room 2 | Simulated | simulated RIR | 0.673 | 11 |
| Room 3 | Simulated | simulated RIR | 1.372 | 16 |
| Room 4 | Measured | AIR, meeting room | 0.303 | 13 |
| Room 5 | Measured | RWCP, meeting-room measurement group | 0.638 | 18 |
| Room 6 | Measured | AIR, stairway | 1.133 | 11 |

<!-- END U193 -->

<!-- BEGIN U194 source-lines 556-556 -->

**中文原文**

注：Room 1–6 为本文案例编号，每个案例采用一条固定 RIR。AIR 和 RWCP 是 OpenSLR28 中相应实测 RIR 的原始数据库。样本数为对应的含噪混响测试样本数，各方法使用相同样本。

**English**

Note: Room 1–6 are case identifiers used in this study. Each case uses one fixed RIR. AIR and RWCP identify the original databases for the corresponding measured RIRs in OpenSLR28. Counts refer to the corresponding noisy reverberant test samples; all methods use the same samples within each case.

<!-- END U194 -->

<!-- BEGIN U195 source-lines 558-558 -->

**中文原文**

图 9 给出了各案例的有符号误差及相对误差分布。在这六个选定案例中，本文方法的 RMSE 和 MAE 均低于三种对比方法，箱体的四分位距也均更小，误差中位数更接近零。这些结果表明，在所选固定 RIR 条件下，本文方法减小了估计误差，且误差分布更集中。

**English**

Figure 9 shows the signed and relative error distributions for each case. In these six selected cases, the proposed method achieves lower RMSE and MAE than the three comparison methods. Its boxes also have smaller interquartile ranges, and its error medians are closer to zero. These results show lower estimation errors and more concentrated error distributions for the selected fixed RIRs.

<!-- END U195 -->

<!-- BEGIN U196 source-lines 560-560 -->

**中文原文**

在两个长混响案例 Room 3 和 Room 6 中，四种方法的误差中位数均为负，表明这些条件下仍存在低估。本文方法在 Room 3（参考 $T_{60}=1.372$ s）和 Room 6（参考 $T_{60}=1.133$ s）中的误差中位数分别为 −59.50 ms 和 −257.00 ms。对于 Room 6，本文方法的 RMSE 为 286.44 ms，低于三种对比方法的 294.19–333.16 ms，但仍存在较大的负偏差。因此，这些案例中的误差降低尚未消除长混响条件下的低估。

**English**

For the two long-reverberation cases, Rooms 3 and 6, all four methods have negative error medians, indicating underestimation under these conditions. The proposed method has median errors of $-59.50$ ms for Room 3, with a reference $T_{60}$ of 1.372 s, and $-257.00$ ms for Room 6, with a reference $T_{60}$ of 1.133 s. For Room 6, its RMSE is 286.44 ms, compared with 294.19–333.16 ms for the three comparison methods. A large negative bias remains, however. Thus, the improvements in these cases do not eliminate underestimation under long-reverberation conditions.

<!-- END U196 -->

<!-- BEGIN U197 source-lines 562-562 -->

![图 9　六个选定 RIR 案例的混响时间估计误差分布](figs/ch5_curves/case_study_boxplot_v2.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U197 -->

<!-- BEGIN U198 source-lines 564-564 -->

**中文原文**

**图 9　六个选定 RIR 案例的 $T_{60}$ 估计误差分布。** (a) 有符号误差，单位为 ms；(b) 相对误差，定义为 $100(\hat T_{60}-T_{60})/T_{60}$，以百分比表示。正值表示高估，负值表示低估。箱体表示第 25 至第 75 百分位数，箱内横线为中位数，须线延伸至最小值和最大值。各案例的样本数见表 4。

**English**

**Figure 9. $T_{60}$ estimation error distributions for six selected RIR cases.** (a) Signed error in ms. (b) Relative error, defined as $100(\hat T_{60}-T_{60})/T_{60}$ and expressed as a percentage. Positive and negative values indicate overestimation and underestimation, respectively. Boxes span the 25th to 75th percentiles, horizontal lines indicate medians, and whiskers extend to the minimum and maximum values. Sample counts are listed in Table 4.

<!-- END U198 -->

<!-- BEGIN U170 source-lines 526-526 -->

**中文原文**

### 5.5 消融实验

**English**

### 5.5 Ablation Experiments

<!-- END U170 -->

<!-- BEGIN U171 source-lines 528-528 -->

**中文原文**

**$T_{60}$ 损失权重敏感性分析。** 图 10 比较不同 $T_{60}$ 损失权重 $\alpha$ 下的估计性能。在所考察的六个取值中，$\alpha=0.05$ 取得最低的平均 RMSE 和 MAE，分别为 92.32 ms 和 55.08 ms。进一步将 $\alpha$ 减小至 0.02 或 0.01，RMSE 分别升至 102.83 ms 和 95.65 ms，表明减小 $T_{60}$ 损失的相对权重并不总能改善估计性能。引入去噪辅助任务本身的效果由表 5 的逐步消融进一步检验。

**English**

**Sensitivity to the $T_{60}$ loss weight.** Figure 10 compares estimation performance for different values of the $T_{60}$ loss weight $\alpha$. Among the six values examined, $\alpha=0.05$ achieves the lowest average RMSE and MAE, at 92.32 ms and 55.08 ms, respectively. Further decreasing $\alpha$ to 0.02 or 0.01 increases the RMSE to 102.83 ms and 95.65 ms, respectively. Thus, reducing the relative weight of the $T_{60}$ loss does not consistently improve estimation performance. The effect of introducing the denoising auxiliary task itself is further examined through the stepwise ablation in Table 5.

<!-- END U171 -->

<!-- BEGIN U172 source-lines 529-529 -->

![图 10　不同混响时间估计损失权重下的 RMSE 和 MAE](figs/ch5_curves/t60_weight_sensitivity_v1.png)

*共享图件；中英文图注见下一对应块。 / Shared image; bilingual caption follows.*

<!-- END U172 -->

<!-- BEGIN U173 source-lines 531-531 -->

**中文原文**

**图 10　$T_{60}$ 损失权重敏感性分析。** 各点为相应指标在四个测试集上的算术均值，RMSE 和 MAE 的单位均为 ms。横轴采用对数刻度。

**English**

**Figure 10. Sensitivity to the $T_{60}$ loss weight.** Each point is the arithmetic mean of the corresponding metric over the four test sets. RMSE and MAE are in ms. The horizontal axis is on a logarithmic scale.

<!-- END U173 -->

<!-- BEGIN U174 source-lines 542-542 -->

**中文原文**

**多任务训练与回归头设计消融。** 为分别考察去噪辅助多任务训练和回归头设计的作用，表 5 比较单任务 MLP、多任务 MLP 和多任务 Fourier-KAN 三种配置。各配置采用相同的数据划分、随机种子 42 和全局批大小 16，回归头 dropout 概率均为 0.1。MLP 回归头以 192 维池化特征为输入，三层隐层维度为 (192,192,64)，隐层采用 ReLU 激活，其回归头参数量与 Fourier-KAN 接近。两组多任务配置均采用 $T_{60}$ 损失权重 $\alpha=0.05$。

**English**

**Ablation of multi-task training and regression head design.** To examine the roles of denoising-aided multi-task training and regression head design separately, Table 5 compares three configurations: single-task MLP, multi-task MLP, and multi-task Fourier-KAN. All configurations use the same data splits, random seed 42, and global batch size of 16, with a regression head dropout rate of 0.1. The MLP regression head takes the 192-dimensional pooled features as input and has three hidden layers with dimensions of (192,192,64) and ReLU activations, giving it a parameter count close to that of the Fourier-KAN head. Both multi-task configurations use a $T_{60}$ loss weight of $\alpha=0.05$.

<!-- END U174 -->

<!-- BEGIN U175 source-lines 544-544 -->

**中文原文**

**表 5　多任务训练与回归头设计消融（四个测试集平均；RMSE/MAE 单位 ms）**

**English**

**Table 5. Ablation of multi-task training and regression head design (average over Tests 1–4; RMSE and MAE in ms).**

<!-- END U175 -->

<!-- BEGIN U176 source-lines 546-550 -->

**中文原文**

| Configuration | 头参数量（K） | RMSE ↓ | MAE ↓ | PCC ↑ | $R^{2}$ ↑ |
|---|---:|---:|---:|---:|---:|
| Single-task (MLP) | 86.529 | 108.99 | 66.29 | 0.9474 | 0.8972 |
| Denoising-aided (MLP) | 86.529 | 97.24 | 59.54 | 0.9590 | 0.9179 |
| Denoising-aided (Fourier-KAN) | 86.369 | **92.32** | **55.08** | **0.9630** | **0.9262** |

**English**

| Configuration | Head parameters (K) | RMSE ↓ | MAE ↓ | PCC ↑ | $R^{2}$ ↑ |
|---|---:|---:|---:|---:|---:|
| Single-task (MLP) | 86.529 | 108.99 | 66.29 | 0.9474 | 0.8972 |
| Denoising-aided (MLP) | 86.529 | 97.24 | 59.54 | 0.9590 | 0.9179 |
| Denoising-aided (Fourier-KAN) | 86.369 | **92.32** | **55.08** | **0.9630** | **0.9262** |

<!-- END U176 -->

<!-- BEGIN U177 source-lines 552-552 -->

**中文原文**

注：括号内表示回归头类型；Single-task 表示仅进行 $T_{60}$ 估计训练，Denoising-aided 表示加入去噪辅助任务。

**English**

Note: Parentheses indicate the regression head type. Single-task denotes training solely for $T_{60}$ estimation, and Denoising-aided denotes the inclusion of the denoising auxiliary task.

<!-- END U177 -->

<!-- BEGIN U178 source-lines 554-554 -->

**中文原文**

**去噪辅助多任务训练的作用。** 如表 5 所示，在保持 MLP 回归头不变的条件下，引入去噪辅助任务后，平均 RMSE 从 108.99 ms 降至 97.24 ms，降低 10.8%；MAE、PCC 和 $R^{2}$ 也均得到改善。

**English**

**Effect of denoising-aided multi-task training.** As shown in Table 5, with the MLP regression head held fixed, adding the denoising auxiliary task reduces average RMSE from 108.99 ms to 97.24 ms, a reduction of 10.8%. MAE, PCC, and $R^{2}$ also improve.

<!-- END U178 -->

<!-- BEGIN U179 source-lines 556-556 -->

**中文原文**

**Fourier-KAN 回归头的作用。** 在相同的多任务设置下，采用 Fourier-KAN 后，平均 RMSE 从匹配 MLP 的 97.24 ms 进一步降至 92.32 ms，降低 5.1%，其余三项指标也均得到改善。

去噪辅助训练的收益在保持 MLP 回归头不变时已经出现，说明这一收益并不依赖 Fourier-KAN 的引入。在此基础上，Fourier-KAN 在相同多任务设置下进一步降低估计误差，表明辅助训练与回归头设计在当前配置下分别带来了改善。

**English**

**Effect of the Fourier-KAN regression head.** Under the same multi-task setting, replacing the MLP regression head with Fourier-KAN further reduces average RMSE from 97.24 ms to 92.32 ms, a reduction of 5.1%, while also improving the other three metrics.

The benefit of denoising-aided training is already observed with the MLP regression head held fixed, indicating that this benefit does not depend on introducing Fourier-KAN. Under the same multi-task setting, Fourier-KAN further reduces estimation error. These comparisons support the contributions of auxiliary training and regression head design in the configuration examined.

<!-- END U179 -->

<!-- BEGIN U180 source-lines 558-558 -->

**中文原文**

表 5 中的头参数量统计各回归头内的全部可训练参数，不包含共享特征提取网络与去噪解码分支。两种回归头的参数量接近，采用相同的特征池化方式与 dropout 概率，但在隐层结构、归一化及 dropout 位置等方面仍有差异。因此，上述结果反映完整回归头设计的比较，不能将全部性能差异归因于 Fourier 基函数形式。

**English**

The head parameter counts in Table 5 include all trainable parameters within each regression head, excluding the shared feature extraction network and denoising decoder branch. The two heads have similar parameter counts and use the same feature pooling method and dropout rate, but differ in hidden-layer structure, normalisation, and dropout placement. These results therefore compare the complete regression head designs, and the performance difference cannot be attributed solely to the Fourier basis formulation.

<!-- END U180 -->

<!-- BEGIN U181 source-lines 560-560 -->

**中文原文**

### 5.6 去噪结果

**English**

### 5.6 Denoising Results

<!-- END U181 -->

<!-- BEGIN U182 source-lines 562-562 -->

**中文原文**

表 6 比较 $\alpha=1$ 与主模型 $\alpha=0.05$ 的去噪质量，并列出含噪输入作为参照。按 §3.5 定义的目标，这些指标反映在保留混响前提下的噪声去除。

**English**

Table 6 compares denoising quality at $\alpha=1$ and at the main model's setting of $\alpha=0.05$, with the noisy input included as a reference. Consistent with the target defined in Section 3.5, these metrics reflect noise removal with reverberation preserved.

<!-- END U182 -->

<!-- BEGIN U183 source-lines 564-564 -->

**中文原文**

**表 6　不同 $T_{60}$ 损失权重下的去噪指标（四个测试集平均）**

**English**

**Table 6. Denoising metrics for different $T_{60}$ loss weights (average over Tests 1–4).**

<!-- END U183 -->

<!-- BEGIN U184 source-lines 566-571 -->

**中文原文**

| 配置 | PESQ ↑ | STOI ↑ | SI-SDR (dB) ↑ | ΔSI-SDR (dB) |
|---|---|---|---|---|
| 含噪输入 | 2.721 | 0.847 | 15.91 | — |
| $\alpha=1$ | 3.178 | 0.907 | 19.79 | +3.88 |
| **Ours**（$\alpha=0.05$） | **3.481** | **0.930** | **21.21** | **+5.30** |

**English**

| Configuration | PESQ ↑ | STOI ↑ | SI-SDR (dB) ↑ | ΔSI-SDR (dB) |
|---|---|---|---|---|
| Noisy input | 2.721 | 0.847 | 15.91 | — |
| $\alpha=1$ | 3.178 | 0.907 | 19.79 | +3.88 |
| **Ours** ($\alpha=0.05$) | **3.481** | **0.930** | **21.21** | **+5.30** |

<!-- END U184 -->

<!-- BEGIN U185 source-lines 573-573 -->

**中文原文**

主模型相比含噪输入获得 +0.76 PESQ、+0.08 STOI 和 +5.30 dB SI-SDR 的提升。结合图 10，$\alpha=0.05$ 相比 $\alpha=1$ 同时获得更低的 $T_{60}$ 估计误差和更高的去噪指标。在这两个权重设置的比较中，估计精度的改善并未伴随去噪质量下降。

**English**

Relative to the noisy input, the main model improves PESQ by +0.76, STOI by +0.08, and SI-SDR by +5.30 dB. Together with Fig. 10, these results show that $\alpha=0.05$ yields both lower $T_{60}$ estimation error and higher denoising scores than $\alpha=1$. Thus, between these two weight settings, the improvement in estimation accuracy is not accompanied by a reduction in denoising quality.

<!-- END U185 -->

<!-- BEGIN U186 source-lines 575-575 -->

---

<!-- END U186 -->

<!-- BEGIN U187 source-lines 577-577 -->

**中文原文**

## 6 结论

**English**

## 6 Conclusion

<!-- END U187 -->

<!-- BEGIN U188 source-lines 579-579 -->

**中文原文**

本文提出一个面向盲 $T_{60}$ 估计的去噪辅助多任务学习框架，联合学习 $T_{60}$ 回归与去噪重建，共享时频 Conformer 特征提取网络，并采用 Fourier-KAN 回归头进行 $T_{60}$ 估计。在四个测试集上，所提模型取得平均 RMSE 92.32 ms，相比单任务 Fourier-KAN 基线降低 17.2%，并优于 BERP、DAMTL 和 noise-aware 等对比方法。消融实验表明，去噪辅助多任务训练使 MLP 模型的平均 RMSE 降低 10.8%；在此基础上，采用参数量接近、dropout 概率相同的 Fourier-KAN 回归头进一步降低 5.1%。权重敏感性分析进一步表明，联合训练的估计性能受到 $T_{60}$ 损失权重的影响，在所考察的取值中，$\alpha=0.05$ 表现最好。

**English**

This paper presents a denoising-aided multi-task learning framework for blind $T_{60}$ estimation that jointly learns $T_{60}$ regression and denoising reconstruction. The tasks share a time–frequency Conformer feature extraction network, and a Fourier-KAN regression head estimates $T_{60}$. Across the four test sets, the proposed model achieves an average RMSE of 92.32 ms, 17.2% lower than that of the single-task Fourier-KAN baseline. It also outperforms comparison methods including BERP, DAMTL, and noise-aware. Ablation experiments show that denoising-aided multi-task training reduces the MLP model's average RMSE by 10.8% relative to single-task training. Under this multi-task setting, replacing the MLP regression head with a Fourier-KAN head that has a similar parameter count and the same dropout rate further reduces average RMSE by 5.1%. The sensitivity analysis further shows that estimation performance under joint training depends on the $T_{60}$ loss weight, with $\alpha=0.05$ performing best among the values examined.

<!-- END U188 -->

<!-- BEGIN U189 source-lines 581-581 -->

**中文原文**

本文仍有若干可拓展之处。其一，在当前测试数据的长混响区间（$T_{60}\in[1.0,1.5]$ s），各方法的估计误差普遍高于短混响区间。所提模型虽降低了该区间的误差，精度仍有提升空间；未来可考察针对性数据增强或样本重加权对长混响估计性能的影响。其二，本文聚焦单通道输入，后续可将该多任务框架推广至多通道场景，或与早期衰减时间、清晰度等其他房间声学参数的联合估计相结合。

**English**

Several extensions remain to be explored. First, in the long-reverberation interval of the current test data ($T_{60}\in[1.0,1.5]$ s), the estimation errors of the methods are generally higher than in the short-reverberation intervals. Although the proposed model reduces errors in this interval, there is still scope to improve accuracy. Future work could examine the effects of targeted data augmentation or sample reweighting on estimation performance under long-reverberation conditions. Second, this work focuses on single-channel inputs. The multi-task framework could be extended to multichannel scenarios or adapted for joint estimation of $T_{60}$ and other room acoustic parameters, such as early decay time and clarity.

<!-- END U189 -->
