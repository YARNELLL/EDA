import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import os

def visualize_separate_entity_features(relation_file, description_file, output_path, num_samples_to_plot=500, id_feature_dim=32):
    """
    使用t-SNE分别可视化三个特征来源的实体分布。
    在三个图中，同一个样本将用相同的颜色表示。

    参数:
    relation_file (str): 'entity_relation.npy' 文件路径。
    description_file (str): 'entity_description.npy' 文件路径。
    output_path (str): 生成的图片保存路径。
    num_samples_to_plot (int): 用于可视化的样本数量。
    id_feature_dim (int): 随机初始化的ID特征维度。
    """
    print("--- 开始运行特征分离可视化程序 ---")

    # --- 1. 加载和准备数据 ---
    try:
        print(f"正在加载特征文件: {relation_file} 和 {description_file}")
        entity_relation = np.load(relation_file)
        entity_description = np.load(description_file)
        assert entity_relation.shape[0] == entity_description.shape[0], "关系特征和描述特征的样本数不匹配！"
        num_total_samples = entity_relation.shape[0]
        print(f"成功加载数据，共 {num_total_samples} 个样本。")

    except FileNotFoundError:
        print("警告: 未找到输入文件。将生成虚拟数据用于演示。")
        num_total_samples = 1000  # 虚拟数据样本量
        entity_relation = np.random.randn(num_total_samples, 768)
        entity_description = np.random.randn(num_total_samples, 768)
        # 让虚拟数据有些许结构，以获得更有趣的图
        # 例如，创建两个簇
        half = num_total_samples // 2
        entity_relation[half:, :] += 2.0 
        entity_description[::2, :] += 1.5
        np.save(relation_file, entity_relation)
        np.save(description_file, entity_description)
        print(f"已创建虚拟数据文件 '{relation_file}' 和 '{description_file}'。")

    # 生成随机初始化的 entity_id 特征
    print(f"正在生成维度为 {id_feature_dim} 的随机ID特征...")
    entity_id = np.random.randn(num_total_samples, id_feature_dim)

    # --- 2. 随机抽样并分配颜色 ---
    if num_samples_to_plot > num_total_samples:
        print(f"警告: 请求的样本数({num_samples_to_plot})大于总样本数({num_total_samples})。将使用所有样本。")
        num_samples_to_plot = num_total_samples
    
    np.random.seed(42)
    sample_indices = np.random.choice(num_total_samples, num_samples_to_plot, replace=False)
    
    # 为每个抽样样本分配唯一的颜色
    colors = plt.cm.viridis(np.linspace(0, 1, num_samples_to_plot))
    
    # 获取三个特征的样本子集
    sampled_relation = entity_relation[sample_indices]
    sampled_description = entity_description[sample_indices]
    sampled_id = entity_id[sample_indices]
    print(f"已随机抽取 {num_samples_to_plot} 个样本，并为每个样本分配了唯一颜色。")

    # --- 3. 对每个特征集分别执行 t-SNE 降维 ---
    tsne_model = TSNE(
        n_components=2, 
        perplexity=30.0, 
        n_iter=1000, 
        random_state=42, 
        verbose=0 # 简化输出
    )
    
    print("正在为 'Relation' 特征运行 t-SNE...")
    tsne_relation = tsne_model.fit_transform(sampled_relation)
    
    print("正在为 'Description' 特征运行 t-SNE...")
    tsne_description = tsne_model.fit_transform(sampled_description)

    print("正在为 'Random ID' 特征运行 t-SNE...")
    tsne_id = tsne_model.fit_transform(sampled_id)
    print("t-SNE 降维完成。")

    # --- 4. 绘制并保存结果 ---
    print(f"正在生成组合图像并保存到: {output_path}")
    plt.style.use('seaborn-v0_8-whitegrid')
    # 创建一个 1x3 的子图布局
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    
    # 图1: Relation Features
    axes[0].scatter(tsne_relation[:, 0], tsne_relation[:, 1], c=colors, s=20, alpha=0.7)
    axes[0].set_title('Distribution by Entity Relation Features', fontsize=16)
    axes[0].set_xlabel('t-SNE Dimension 1')
    axes[0].set_ylabel('t-SNE Dimension 2')
    
    # 图2: Description Features
    axes[1].scatter(tsne_description[:, 0], tsne_description[:, 1], c=colors, s=20, alpha=0.7)
    axes[1].set_title('Distribution by Entity Description Features', fontsize=16)
    axes[1].set_xlabel('t-SNE Dimension 1')
    
    # 图3: Random ID Features (预期结果是无结构的随机散点)
    axes[2].scatter(tsne_id[:, 0], tsne_id[:, 1], c=colors, s=20, alpha=0.7)
    axes[2].set_title('Distribution by Random ID Features', fontsize=16)
    axes[2].set_xlabel('t-SNE Dimension 1')
    
    fig.suptitle('t-SNE Visualization of Different Feature Spaces (Same Color = Same Sample)', fontsize=20)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # 调整布局以适应主标题

    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")

    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"图像已成功保存到: {output_path}")
    
    # 显示图像
    plt.show()

    print("--- 程序运行结束 ---")

def visualize_entity_features(relation_file, description_file, output_path, num_samples_to_plot=500, id_feature_dim=32):
    """
    使用t-SNE可视化实体特征的分布。

    参数:
    relation_file (str): 'entity_relation.npy' 文件路径。
    description_file (str): 'entity_description.npy' 文件路径。
    output_path (str): 生成的图片保存路径。
    num_samples_to_plot (int): 用于可视化的样本数量。
    id_feature_dim (int): 随机初始化的ID特征维度。
    """
    print("--- 开始运行特征可视化程序 ---")

    # --- 1. 加载和准备数据 ---
    try:
        print(f"正在加载特征文件: {relation_file} 和 {description_file}")
        entity_relation = np.load(relation_file)
        entity_description = np.load(description_file)
        # 确保两个文件的样本数一致
        assert entity_relation.shape[0] == entity_description.shape[0], "关系特征和描述特征的样本数不匹配！"
        num_total_samples = entity_relation.shape[0]
        print(f"成功加载数据，共 {num_total_samples} 个样本。")

    except FileNotFoundError:
        print("警告: 未找到输入文件。将生成虚拟数据用于演示。")
        num_total_samples = 1000  # 虚拟数据样本量
        # 创建并保存虚拟数据
        entity_relation = np.random.randn(num_total_samples, 768)
        entity_description = np.random.randn(num_total_samples, 768)
        np.save(relation_file, entity_relation)
        np.save(description_file, entity_description)
        print(f"已创建虚拟数据文件 '{relation_file}' 和 '{description_file}'。")

    # 生成随机初始化的 entity_id 特征
    print(f"正在生成维度为 {id_feature_dim} 的随机ID特征...")
    entity_id = np.random.randn(num_total_samples, id_feature_dim)

    # 将三个特征拼接成一个大的特征向量
    combined_features = np.concatenate([entity_relation, entity_description, entity_id], axis=1)
    print(f"特征拼接完成，总特征维度: {combined_features.shape[1]}")

    # --- 2. 随机抽样 ---
    # t-SNE在大数据集上计算非常慢，所以通常只对子集进行可视化
    if num_samples_to_plot > num_total_samples:
        print(f"警告: 请求的样本数({num_samples_to_plot})大于总样本数({num_total_samples})。将使用所有样本。")
        num_samples_to_plot = num_total_samples
    
    # 使用固定的随机种子，确保每次抽样结果一致
    np.random.seed(42)
    sample_indices = np.random.choice(num_total_samples, num_samples_to_plot, replace=False)
    sampled_features = combined_features[sample_indices, :]
    print(f"已随机抽取 {num_samples_to_plot} 个样本用于t-SNE分析。")

    # --- 3. 执行 t-SNE 降维 ---
    print("正在运行 t-SNE 算法... (这可能需要一些时间)")
    tsne = TSNE(
        n_components=2,          # 降至2维
        perplexity=30.0,         # 通常在5-50之间，是t-SNE的关键参数
        n_iter=1000,             # 迭代次数
        random_state=42,         # 保证结果可复现
        verbose=1                # 显示进度
    )
    tsne_results = tsne.fit_transform(sampled_features)
    print("t-SNE 降维完成。")

    # --- 4. 绘制并保存结果 ---
    print(f"正在生成图像并保存到: {output_path}")
    plt.style.use('seaborn-v0_8-whitegrid') # 使用美观的绘图风格
    plt.figure(figsize=(12, 10))
    
    plt.scatter(
        tsne_results[:, 0], 
        tsne_results[:, 1],
        s=15,           # 点的大小
        alpha=0.6       # 透明度
    )
    
    plt.title('t-SNE Visualization of Combined Entity Features', fontsize=16)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.grid(True)
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")

    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"图像已成功保存到: {output_path}")
    
    # 显示图像（如果您在本地运行而不是服务器）
    plt.show()

    print("--- 程序运行结束 ---")

def visualize_aligned_features(relation_file, description_file, output_path, 
                               num_samples=50, id_feature_dim=32, 
                               align_method='pca', target_dim_pca=64):
    """
    使用t-SNE在同一张图中可视化三个来源的特征，并预先处理维度不匹配的问题。
    - 优先加载真实数据，若失败则创建虚拟数据。
    - 同一样本使用相同颜色。
    - 不同特征来源使用不同标记。

    参数:
    relation_file (str): 'entity_relation.npy' 文件路径。
    description_file (str): 'entity_description.npy' 文件路径。
    output_path (str): 生成的图片保存路径。
    num_samples (int): 用于可视化的样本数量。
    id_feature_dim (int): 随机ID特征的维度。
    align_method (str): 维度对齐方法，可选 'pca' (推荐) 或 'padding'。
    target_dim_pca (int): 使用PCA时，目标降维的维度。
    """
    print(f"--- 使用 '{align_method}' 方法进行特征可视化 ---")

    # --- 1. 加载和准备数据 ---
    try:
        # 优先尝试加载真实数据文件
        print(f"正在尝试加载真实数据文件: '{relation_file}' 和 '{description_file}'")
        entity_relation = np.load(relation_file)
        entity_description = np.load(description_file)
        print("成功加载真实数据。")

    except FileNotFoundError:
        # 如果文件不存在，则创建虚拟数据用于演示
        print(f"\n警告: 未找到输入文件。")
        print("将创建维度不同的虚拟数据用于演示 (relation: 100-dim, description: 768-dim)。")
        num_total_samples = 1000
        entity_relation = np.random.randn(num_total_samples, 100)    # 模拟100维
        entity_description = np.random.randn(num_total_samples, 768) # 模拟768维
        
        # 将创建的虚拟数据保存，方便下次直接加载
        np.save(relation_file, entity_relation)
        np.save(description_file, entity_description)
        print(f"已创建并保存虚拟数据文件 '{relation_file}' 和 '{description_file}'。\n")

    # 检查样本数是否一致
    assert entity_relation.shape[0] == entity_description.shape[0], "关系特征和描述特征的样本数不匹配！"
    
    num_total_samples = entity_relation.shape[0]
    
    # 生成随机ID特征
    entity_id = np.random.randn(num_total_samples, id_feature_dim)
    
    print(f"原始维度: Relation={entity_relation.shape[1]}, Description={entity_description.shape[1]}, ID={entity_id.shape[1]}")

    # --- 2. 抽样 ---
    if num_samples > num_total_samples:
        print(f"警告: 请求的样本数({num_samples})大于总样本数({num_total_samples})。将使用所有样本。")
        num_samples = num_total_samples
        
    np.random.seed(42)
    sample_indices = np.random.choice(num_total_samples, num_samples, replace=False)
    
    sampled_relation = entity_relation[sample_indices]
    sampled_description = entity_description[sample_indices]
    sampled_id = entity_id[sample_indices]
    
    # --- 3. 维度对齐 ---
    print(f"\n正在对齐特征维度...")
    if align_method == 'pca':
        print(f"使用PCA将所有特征投影到 {target_dim_pca} 维。")
        # 为每个特征集单独拟合PCA模型
        pca_relation = PCA(n_components=target_dim_pca, random_state=42)
        pca_description = PCA(n_components=target_dim_pca, random_state=42)
        pca_id = PCA(n_components=target_dim_pca, random_state=42)
        
        aligned_relation = pca_relation.fit_transform(sampled_relation)
        aligned_description = pca_description.fit_transform(sampled_description)
        aligned_id = pca_id.fit_transform(sampled_id)
        
    elif align_method == 'padding':
        max_dim = max(sampled_relation.shape[1], sampled_description.shape[1], sampled_id.shape[1])
        print(f"使用零填充将所有特征对齐到最大维度: {max_dim}。")
        
        def pad_features(features, target_dim):
            # 创建一个目标维度的零矩阵
            padded = np.zeros((features.shape[0], target_dim))
            # 将原始特征复制到零矩阵的左侧
            padded[:, :features.shape[1]] = features
            return padded

        aligned_relation = pad_features(sampled_relation, max_dim)
        aligned_description = pad_features(sampled_description, max_dim)
        aligned_id = pad_features(sampled_id, max_dim)
    else:
        raise ValueError("align_method 必须是 'pca' 或 'padding'")

    print(f"对齐后维度: Relation={aligned_relation.shape[1]}, Description={aligned_description.shape[1]}, ID={aligned_id.shape[1]}\n")

    # --- 4. 合并特征并执行 t-SNE ---
    combined_features_for_tsne = np.concatenate([aligned_relation, aligned_description, aligned_id], axis=0)
    
    print("正在运行 t-SNE 算法...")
    tsne = TSNE(n_components=2, perplexity=min(30.0, num_samples - 1), n_iter=1000, random_state=42, verbose=1)
    tsne_results = tsne.fit_transform(combined_features_for_tsne)
    print("t-SNE 降维完成。")

    # --- 5. 绘制结果 ---
    colors = plt.cm.tab20(np.linspace(0, 1, num_samples))
    markers = ['o', 's', '^']
    labels = ['Relation Features', 'Description Features', 'Random ID Features']
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.figure(figsize=(14, 12))
    
    for i in range(3):
        start_index = i * num_samples
        end_index = (i + 1) * num_samples
        subset_results = tsne_results[start_index:end_index]
        plt.scatter(
            subset_results[:, 0], subset_results[:, 1],
            c=colors, marker=markers[i], s=80, alpha=0.8,
            label=f"{labels[i]} (Aligned)"
        )
        
    plt.title(f't-SNE Visualization using {align_method.upper()} Alignment ({num_samples} Samples)', fontsize=18)
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.legend(title="Feature Source", fontsize=12, loc="best")
    plt.grid(True)
    
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n图像已成功保存到: {output_path}")    
    plt.show()

if __name__ == '__main__':
    # --- 配置参数 ---
    
    # 1. 输入文件路径
    RELATION_FILE = './data/embeddings/entity_relation.npy'
    DESCRIPTION_FILE = './data/embeddings/entity_description.npy'
    
    # 2. 指定输出路径和文件名
    OUTPUT_PATH_1 = 'output/feature_distribution_tsne.png'
    OUTPUT_PATH_2 = 'output/feature_distribution_separate_tsne.png'
    OUTPUT_PATH_3 = 'output/feature_distribution_combined_markers.png'
    
    # 3. 指定用于可视化的样本数量 (t-SNE在几千个样本上效果较好，数量过多会非常慢)
    NUM_SAMPLES = 10
    
    # 4. 指定随机ID特征的维度
    ID_DIM = 256

    # 切换此选项来比较两种方法的效果: 'pca' 或 'padding'
    ALIGN_METHOD = 'pca' 
    
    # 仅当 ALIGN_METHOD = 'pca' 时此参数有效
    TARGET_DIM_PCA = 5

    # 调用主函数
    # visualize_entity_features(
    #     relation_file=RELATION_FILE,
    #     description_file=DESCRIPTION_FILE,
    #     output_path=OUTPUT_PATH_1,
    #     num_samples_to_plot=NUM_SAMPLES,
    #     id_feature_dim=ID_DIM
    # )

    # visualize_separate_entity_features(
    #     relation_file=RELATION_FILE,
    #     description_file=DESCRIPTION_FILE,
    #     output_path=OUTPUT_PATH_2,
    #     num_samples_to_plot=NUM_SAMPLES,
    #     id_feature_dim=ID_DIM
    # )

    visualize_aligned_features(
        relation_file=RELATION_FILE,
        description_file=DESCRIPTION_FILE,
        output_path=OUTPUT_PATH_3,
        num_samples=NUM_SAMPLES,
        id_feature_dim=ID_DIM,
        align_method=ALIGN_METHOD,
        target_dim_pca=TARGET_DIM_PCA
    )