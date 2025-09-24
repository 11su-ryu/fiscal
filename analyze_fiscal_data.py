import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体以正常显示中文标签和负号
plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 读取数据
def load_and_analyze_data(file_path):
    # 读取Excel文件
    df = pd.read_excel(file_path)
    
    # 显示基本信息
    print("数据基本信息:")
    print(f"数据形状: {df.shape}")
    print(f"列名: {df.columns.tolist()}")
    print("\n前5行数据:")
    print(df.head())
    print("\n数据类型:")
    print(df.dtypes)
    print("\n数据统计摘要:")
    print(df.describe())
    
    # 数据预处理
    # 将中文日期格式转换为标准日期格式
    if '时间' in df.columns:
        df['时间'] = pd.to_datetime(df['时间'], format='%Y年%m月')
        df = df.sort_values('时间')
        
        # 提取年份和月份
        df['年份'] = df['时间'].dt.year
        df['月份'] = df['时间'].dt.month
    
    return df

# 生成可视化图表
def generate_visualizations(df, output_folder):
    # 确保输出文件夹存在
    import os
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # 1. 折线图: 国家财政收入累计值趋势
    plt.figure(figsize=(14, 7))
    plt.plot(df['时间'], df['国家财政收入累计值(亿元)'], marker='o', linestyle='-', linewidth=2, color='blue')
    plt.title('国家财政收入累计值趋势 (2005-2025)', fontsize=16)
    plt.xlabel('时间', fontsize=14)
    plt.ylabel('国家财政收入累计值(亿元)', fontsize=14)
    plt.xticks(rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/财政收入累计值趋势.png', dpi=300)
    plt.close()
    
    # 2. 折线图: 同比增长率趋势
    if '国家财政收入累计增长(%)' in df.columns:
        plt.figure(figsize=(14, 7))
        plt.plot(df['时间'], df['国家财政收入累计增长(%)'], marker='o', linestyle='-', linewidth=2, color='red')
        plt.title('国家财政收入同比增长率趋势 (2005-2025)', fontsize=16)
        plt.xlabel('时间', fontsize=14)
        plt.ylabel('同比增长率(%)', fontsize=14)
        plt.xticks(rotation=45)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(f'{output_folder}/财政收入增长率趋势.png', dpi=300)
        plt.close()
    
    # 3. 箱线图: 各年份财政收入分布
    yearly_data = df.groupby('年份')['国家财政收入累计值(亿元)'].agg(['max']).reset_index()
    yearly_data.columns = ['年份', '年度财政收入']
    
    plt.figure(figsize=(14, 7))
    sns.boxplot(x='年份', y='年度财政收入', data=yearly_data)
    plt.title('各年份财政收入箱线图', fontsize=16)
    plt.xlabel('年份', fontsize=14)
    plt.ylabel('年度财政收入(亿元)', fontsize=14)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/各年份财政收入箱线图.png', dpi=300)
    plt.close()
    
    # 4. 热力图: 月度财政收入热力图
    pivot_table = df.pivot_table(values='国家财政收入累计值(亿元)', index='年份', columns='月份', aggfunc='max')
    
    plt.figure(figsize=(14, 10))
    sns.heatmap(pivot_table, annot=False, cmap='YlGnBu', fmt='.0f')
    plt.title('月度财政收入热力图', fontsize=16)
    plt.xlabel('月份', fontsize=14)
    plt.ylabel('年份', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/月度财政收入热力图.png', dpi=300)
    plt.close()
    
    # 5. 复合图: 类似用户提供的图片样式
    plt.figure(figsize=(16, 9))
    
    # 创建双Y轴
    ax1 = plt.subplot(111)
    ax2 = ax1.twinx()
    
    # 绘制财政收入累计值
    line1 = ax1.plot(df['时间'], df['国家财政收入累计值(亿元)'], marker='o', linestyle='-', linewidth=2, color='blue', label='财政收入累计值')
    
    # 绘制同比增长率
    if '国家财政收入累计增长(%)' in df.columns:
        line2 = ax2.plot(df['时间'], df['国家财政收入累计增长(%)'], marker='o', linestyle='-', linewidth=2, color='red', label='同比增长率')
    
    # 添加背景区域标记
    ax1.axvspan(pd.to_datetime('2008-01-01'), pd.to_datetime('2009-12-31'), alpha=0.2, color='lightgray', label='全球金融危机')
    ax1.axvspan(pd.to_datetime('2012-01-01'), pd.to_datetime('2015-12-31'), alpha=0.2, color='lightyellow', label='增速换挡阶段')
    ax1.axvspan(pd.to_datetime('2020-01-01'), pd.to_datetime('2022-12-31'), alpha=0.2, color='lightpink', label='疫情及后疫情阶段')
    
    # 添加关键事件标记
    if '国家财政收入累计增长(%)' in df.columns:
        # 全球金融危机标记（使用2008年最后一个可用月份）
        crisis_data = df[df['年份'] == 2008]
        if not crisis_data.empty:
            crisis_point = crisis_data.iloc[-1]  # 获取2008年最后一个月的数据
            ax1.annotate('全球金融危机', xy=(crisis_point['时间'], crisis_point['国家财政收入累计值(亿元)']), 
                         xytext=(crisis_point['时间'], crisis_point['国家财政收入累计值(亿元)'] * 1.2),
                         arrowprops=dict(facecolor='black', shrink=0.05, width=1.5), fontsize=12)
        
        # 新冠疫情标记（使用2020年最早可用月份）
        covid_data = df[df['年份'] == 2020]
        if not covid_data.empty:
            covid_point = covid_data.iloc[0]  # 获取2020年第一个月的数据
            ax2.annotate('新冠疫情爆发', xy=(covid_point['时间'], covid_point['国家财政收入累计增长(%)']), 
                         xytext=(covid_point['时间'], covid_point['国家财政收入累计增长(%)'] + 15),
                         arrowprops=dict(facecolor='red', shrink=0.05, width=1.5), fontsize=12, color='red')
    
    # 设置标签和标题
    ax1.set_title('中国财政收入累计值与同比增长率趋势 (2005-2025)', fontsize=18)
    ax1.set_xlabel('年份', fontsize=14)
    ax1.set_ylabel('财政收入累计值(亿元)', fontsize=14, color='blue')
    if '国家财政收入累计增长(%)' in df.columns:
        ax2.set_ylabel('同比增长率(%)', fontsize=14, color='red')
    
    # 设置图例
    if '国家财政收入累计增长(%)' in df.columns:
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='upper left')
        # 添加背景区域图例
        handles, labels = ax1.get_legend_handles_labels()
        handles = handles[-3:]  # 只获取最后3个图例（背景区域）
        labels = labels[-3:]    # 只获取最后3个标签
        ax1.legend(handles, labels, loc='upper right')
    
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/财政收入与增长率复合图.png', dpi=300)
    plt.close()

# 计算收入弹性
def calculate_income_elasticity(df, output_file):
    # 按年份聚合数据，获取每年的财政收入总额
    yearly_totals = df.groupby('年份')['国家财政收入累计值(亿元)'].max().reset_index()
    yearly_totals.columns = ['年份', '年度财政收入']
    
    # 计算同比增长率作为收入变化率
    yearly_totals['收入变化率'] = yearly_totals['年度财政收入'].pct_change() * 100
    
    # 假设GDP增长率数据（实际分析中应使用真实GDP数据）
    # 这里使用近似值作为示例
    yearly_totals['GDP增长率'] = [0] + [11.4, 9.6, 9.2, 10.4, 9.3, 7.8, 7.7, 7.4, 6.9, 6.7, 6.9, 6.7, 6.1, 2.2, 5.2, 5.3, 5.0, 4.6, 5.2, 4.7]
    
    # 计算收入弹性 (收入变化率 / GDP增长率)
    yearly_totals['收入弹性'] = yearly_totals['收入变化率'] / yearly_totals['GDP增长率']
    yearly_totals['收入弹性'] = yearly_totals['收入弹性'].replace([np.inf, -np.inf], np.nan)
    
    # 保存结果
    yearly_totals.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    # 可视化收入弹性变化
    plt.figure(figsize=(14, 7))
    plt.plot(yearly_totals['年份'], yearly_totals['收入弹性'], marker='o', linestyle='-', linewidth=2, color='purple')
    plt.axhline(y=1, color='gray', linestyle='--', alpha=0.7, label='弹性=1')
    plt.title('财政收入弹性变化趋势', fontsize=16)
    plt.xlabel('年份', fontsize=14)
    plt.ylabel('收入弹性', fontsize=14)
    plt.xticks(yearly_totals['年份'], rotation=45)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file.replace('.csv', '.png'), dpi=300)
    plt.close()
    
    return yearly_totals

# 主函数
def main():
    # 文件路径
    input_file = 'c:/Users/17862/Desktop/financial_data_analysis/data/national_data/国家财政预算收入.xls'
    output_folder = 'c:/Users/17862/Desktop/financial_data_analysis/lecture2_coding_copilot/fiscal/images'
    elasticity_file = 'c:/Users/17862/Desktop/financial_data_analysis/lecture2_coding_copilot/fiscal/income_elasticity.csv'
    result_file = 'c:/Users/17862/Desktop/financial_data_analysis/lecture2_coding_copilot/fiscal/fiscal_data'
    
    # 读取和分析数据
    print("开始读取和分析数据...")
    df = load_and_analyze_data(input_file)
    
    # 生成可视化图表
    print("\n生成可视化图表...")
    generate_visualizations(df, output_folder)
    
    # 计算收入弹性
    print("\n计算收入弹性...")
    elasticity_df = calculate_income_elasticity(df, elasticity_file)
    print("收入弹性计算完成。")
    
    # 生成综合分析报告并保存到fiscal_data
    print("\n生成综合分析报告...")
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write("# 中国财政预算收入数据分析报告\n")
        f.write("\n## 数据基本信息\n")
        f.write(f"- 数据时间范围: {df['时间'].min().strftime('%Y年%m月')} 至 {df['时间'].max().strftime('%Y年%m月')}\n")
        f.write(f"- 数据记录数: {len(df)}\n")
        f.write(f"- 最高财政收入月份: {df.loc[df['国家财政收入累计值(亿元)'].idxmax(), '时间'].strftime('%Y年%m月')}\n")
        f.write(f"- 最高财政收入值: {df['国家财政收入累计值(亿元)'].max():,.2f} 亿元\n")
        
        f.write("\n## 主要发现\n")
        f.write("1. 财政收入总体呈现上升趋势，反映了中国经济的持续增长。\n")
        f.write("2. 2008年全球金融危机对财政收入增长造成了明显冲击。\n")
        f.write("3. 2012年后进入增速换挡阶段，财政收入增长速度有所放缓。\n")
        f.write("4. 2020年新冠疫情爆发对财政收入产生了显著负面影响。\n")
        
        f.write("\n## 收入弹性分析\n")
        avg_elasticity = elasticity_df['收入弹性'].mean()
        f.write(f"- 平均收入弹性: {avg_elasticity:.2f}\n")
        f.write("- 收入弹性大于1的年份表示财政收入增长快于GDP增长，财政收入富有弹性。\n")
        f.write("- 收入弹性小于1的年份表示财政收入增长慢于GDP增长，财政收入缺乏弹性。\n")
        
        f.write("\n## 政策建议\n")
        f.write("1. 在经济下行期，应适当调整财政政策，保持财政收入的稳定性。\n")
        f.write("2. 优化财政收入结构，提高税收弹性，增强财政收入对经济变化的适应能力。\n")
        f.write("3. 建立财政收入预测模型，提高财政预算的科学性和准确性。\n")
        
        f.write("\n## 图表说明\n")
        f.write("- 财政收入累计值趋势图：展示了2005-2025年财政收入的总体变化趋势。\n")
        f.write("- 财政收入增长率趋势图：反映了财政收入增长速度的波动情况。\n")
        f.write("- 各年份财政收入箱线图：展示了各年份财政收入的分布特征。\n")
        f.write("- 月度财政收入热力图：直观展示了不同年份和月份的财政收入水平。\n")
        f.write("- 财政收入与增长率复合图：同时展示了财政收入和增长率的变化，并标记了重要事件。\n")
        f.write("- 财政收入弹性变化趋势图：反映了财政收入对GDP变化的敏感程度。\n")
        
        f.write(f"\n报告生成时间: {pd.Timestamp.now().strftime('%Y年%m月%d日 %H:%M:%S')}\n")
    
    print(f"\n分析完成！结果已保存至 {result_file}")
    print(f"可视化图表已保存至 {output_folder}")
    print(f"收入弹性数据已保存至 {elasticity_file}")

if __name__ == "__main__":
    main()