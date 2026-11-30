# 核心公式与实现约定

代码实现“分类与定位双退化耐受边界”的第一版。记原版检测器为学生 fθ，EMA 教师 fθ̄。固定同一几何增强后的图像及 GT，生成三个视图：

\[x^{(k)}=A(x^{(0)};s_k,\xi),\quad (s_0,s_1,s_2)=(0,0.35,0.70).\]

同一轨迹共享天气类型和随机场，A 不移动像素坐标。每批次等概率选择学生级别 k∈{1,2}。教师以 eval 模式、停止梯度计算全部视图。

对教师原图分配给 GT j 的正候选集合 Pj，以与该 GT 的 IoU 最大者为代表 ij；并列时取索引最小者。后续全部级别固定该候选位置，不重新匹配教师目标：

\[i_j=\arg\max_{i\in P_j}\operatorname{IoU}(\bar b_i^{(0)},b_j).\]

没有原图正候选的 GT 不参与辅助损失，但仍保留完整 GT 主监督。分类质量使用 sigmoid 概率的正确类别边际，定位质量使用与 GT 的 IoU：

\[m_j^{(k)}=\bar p_{i_j,y_j}^{(k)}-\max_{c\ne y_j}\bar p_{i_j,c}^{(k)},\quad u_j^{(k)}=\operatorname{IoU}(\bar b_{i_j}^{(k)},b_j).\]

分别判断绝对质量及相对原图的下降量：

\[r_{j,c}^{(k)}=\mathbf1[m_j^{(k)}\ge\gamma]\mathbf1[m_j^{(0)}-m_j^{(k)}\le\delta_c],\]
\[r_{j,l}^{(k)}=\mathbf1[u_j^{(k)}\ge\tau]\mathbf1[u_j^{(0)}-u_j^{(k)}\le\delta_l].\]

默认 γ=0.05，τ=0.50，δc=δl=0.15。参数需在训练内部校准集校准，不能利用官方最终验证集调参。

采用连续可靠前缀，失效后即使质量恢复也不能重新进入可靠前缀：

\[h_{j,t}^{(k)}=\prod_{v=0}^{k}r_{j,t}^{(v)},\quad B_{j,t}=\sum_{k=0}^{2}h_{j,t}^{(k)}-1,\quad t\in\{c,l\}.\]

B=-1 表示原图就不可靠；B=0/1 是观测到的可靠边界；B=2 表示右截尾，即轨迹内未观测到失效，不能称为已定位真实边界。

对学生级别 k，分类与定位分别取最近的、更弱的可靠教师参照：

\[a_{j,t}=\min(B_{j,t},k-1).\]

仅当 B≥0、k≤B+1 且学生同位置候选仍被分配给同一 GT j 时有效。无效的参照索引在实现中安全截为 0，但其损失权重严格为零。

\[v_{j,t}=\mathbf1[B_{j,t}\ge0]\mathbf1[k\le B_{j,t}+1]\mathbf1[\operatorname{assign}_{\theta,k}(i_j)=j].\]

观察到边界时强调边界附近；右截尾只保留小的常数权重：

\[w_{j,t}=v_{j,t}\begin{cases}\exp[-(k-B_{j,t})^2/(2\sigma^2)],&B_{j,t}<2,\\\eta,&B_{j,t}=2.\end{cases}\]

默认 σ=1、η=0.1。所有路由、参照、权重均停止梯度。

分类对齐所有类别的教师 sigmoid 概率，定位对齐各自任务选择的教师框：

\[\ell_{j,c}=\frac1C\sum_c\operatorname{BCEWithLogits}(z_{\theta,i_j,c}^{(k)},\operatorname{sg}(\bar p_{i_j,c}^{(a_{j,c})})),\]
\[\ell_{j,l}=1-\operatorname{IoU}(b_{\theta,i_j}^{(k)},\operatorname{sg}(\bar b_{i_j}^{(a_{j,l})})).\]

按有效对象数归一化，不按权重和归一化，避免小可靠权重被抵消。空集合返回与学生图相连的可微零值：

\[L_t=\frac{\sum_j w_{j,t}\ell_{j,t}}{\max(1,\sum_j v_{j,t})}.\]

保留强视图上的完整原版 GT 检测损失，包括 box、cls、DFL；只增加辅助项：

\[L=L_{GT}(x^{(k)},Y)+\alpha(e)(\lambda_cL_c+\lambda_lL_l).\]

默认 λc=0.25、λl=0.50。按 0 起始 epoch e：

\[\alpha(e)=\max(0,\min(1,(e-E_w+1)/E_r)),\quad E_w=3,\ E_r=5.\]

实现遵循 Ultralytics 的按 batch 放大约定，主损失和两个辅助项统一乘 batch size 后传入优化器，日志记录乘 batch 前的分量。FP32 解码、概率和 IoU 运算用于辅助路由及损失，保留到学生输出的梯度。

每个优化器步骤后，复用框架 EMA 作为教师和验证模型，固定衰减 μ=0.999：

\[\bar\theta\leftarrow\mu\bar\theta+(1-\mu)\theta.\]

浮点缓冲区依框架 EMA 规则更新，教师始终 eval 且没有梯度。推理只运行保存的单个 EMA 检测器，不需要天气生成、边界估计或额外教师。
