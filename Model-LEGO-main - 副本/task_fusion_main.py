import os
import torch
from copy import deepcopy

# 导入 LEGO 核心逻辑
from core.relevant_feature_identifying import RelevantFeatureIdentifying
from core.model_disassemble import disassemble  # 建议将原 disassemble 逻辑封装或通过命令行调用

# 导入异构合并核心逻辑
from core_merging.model_merger import ModelMerge
from core_merging.graphs.resnet_graph import ResNetGraph
from core_merging.matching_functions import match_tensors_zipit
from core_merging.metric_calculators import CovarianceMetric

# 导入对齐与辅助工具
from resnet_fusion_merging_auto import generate_weight_remap, align_models
from utils_merging import reset_bn_stats, evaluate_model
import loaders  # LEGO 的数据加载器


def run_task_fusion():
    # --- 1. 环境与参数配置 ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = 10
    target_label = [0]  # 我们提取负责类别 0 的组件
    save_dir = './fusion_results'
    os.makedirs(save_dir, exist_ok=True)

    # --- 2. 加载原始模型 (ResNet-26 & ResNet-50) ---
    # 注意：合并阶段建议使用 resnets_hetero.py 中的定义以适配计算图提取
    import models.resnets_hetero as hetero_models
    model_26 = hetero_models.resnet26(num_classes=num_classes).to(device)
    model_50 = hetero_models.resnet50(num_classes=num_classes).to(device)

    # 加载预训练权重 (请替换为你的实际路径)
    # model_26.load_state_dict(torch.load('resnet26_cifar10.pth'))
    # model_50.load_state_dict(torch.load('resnet50_cifar10.pth'))

    # --- 3. LEGO 阶段：提取类别 0 的任务组件 ---
    # 为两个模型分别识别相关特征
    data_loader = loaders.load_data('./data', 'cifar10', data_type='test')

    models_to_extract = [
        {'name': 'resnet26', 'model': model_26, 'path': 'extract_26'},
        {'name': 'resnet50', 'model': model_50, 'path': 'extract_50'}
    ]

    extracted_components = []
    for item in models_to_extract:
        # 运行 RFI 识别掩码
        rfi = RelevantFeatureIdentifying(
            modules=list(item['model'].modules()),
            num_classes=num_classes,
            save_dir=item['path']
        )
        # 此处省略推理循环，逻辑参考 relevant_feature_identifying.py
        # rfi.identify() 会在 item['path']/masks 下生成 mask_layerX.pt

        # 执行拆解剪枝，得到组件模型
        # 注意：这里需要调用 disassemble 逻辑，提取 target_label=[0] 的部分
        comp_model = deepcopy(item['model'])
        # 实际操作中需调用 disassemble() 并传入对应的 mask 路径
        extracted_components.append(comp_model)

    comp_26_0 = extracted_components[0]
    comp_50_0 = extracted_components[1]

    # --- 4. 异构合并阶段：对齐组件 ---
    # 建立 ResNet-50 到 ResNet-26 的层映射
    blocks_50 = [8, 8, 8]  # ResNet-50 的阶段结构
    blocks_26 = [4, 4, 4]  # ResNet-26 的阶段结构

    # 使用统一对齐策略 (unialign)
    weight_remap = generate_weight_remap(
        blocks_50, blocks_26,
        comp_26_0.state_dict(),
        verbose=True
    )

    # 结构对齐：将 26 层权重映射到 50 层的架构模板中
    ba = [comp_50_0]
    bb = [comp_26_0]
    align_models(ba, bb, weight_remap)

    # --- 5. 异构合并阶段：融合权重 ---
    # 构建计算图以感知拆解后的通道变化
    graphs = [
        ResNetGraph(ba[0]).graphify(),
        ResNetGraph(bb[0]).graphify()
    ]

    # 初始化合并类
    merge_model = ModelMerge(*graphs, device=device)

    # 使用 ZipIt! 算法计算转换矩阵
    # 需要类 0 的数据来计算协方差矩阵以进行匹配
    merge_model.transform(
        deepcopy(ba[0]),
        data_loader,  # 这里建议仅传入类别 0 的样本进行校准
        transform_fn=match_tensors_zipit,
        metric_classes=(CovarianceMetric,)
    )

    # --- 6. 后处理与评估 ---
    final_model = merge_model.merged_model
    # 合并后必须重置 BN 统计信息
    reset_bn_stats(final_model, data_loader)

    # 保存结果
    torch.save(final_model.state_dict(), os.path.join(save_dir, 'merged_class0_model.pth'))
    print("任务融合完成！目标模型已保存。")


if __name__ == '__main__':
    run_task_fusion()