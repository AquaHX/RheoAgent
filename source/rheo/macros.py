############ material type #############
WATER          = 0
MILK           = 1
COFFEE         = 2
ELASTIC        = 3
ICECREAM       = 4
RIGID          = 5
RIGID_HEAVY    = 6
RIGID_LIGHT    = 7
MILK_VIS       = 8
COFFEE_VIS     = 9
ELASTIC_DEMO   = 10
PLASTIC_DEMO   = 11
INVISCID_DEMO  = 12
VISCOUS_DEMO   = 13
INVISCID_DEMO2 = 14
INVISCID_DEMO3 = 15
ICECREAM1      = 16
THICK_CREAM    = 17  # 非牛顿粘稠材料（剪切变稀，有屈服应力）

# Herschel-Bulkley 模型常见材料
WATER_NEWTON   = 18  # 牛顿流体（n=1, τ_y=0）
HONEY          = 19  # 蜂蜜（剪切变稀，n<1）
KETCHUP        = 20  # 番茄酱（剪切变稀+屈服应力，n<1, τ_y>0）
TOOTHPASTE     = 21  # 牙膏（剪切变稀+屈服应力，n<1, τ_y>0）
BLOOD          = 22  # 血液（剪切变稀，n<1）
PAINT          = 23  # 油漆（剪切变稀，n<1）
CORNSTARCH     = 24  # 玉米淀粉浆（剪切增稠，n>1）
SILLY_PUTTY    = 25  # 橡皮泥（剪切增稠，n>1）
YOGURT         = 26  # 酸奶（剪切变稀+屈服应力，n<1, τ_y>0）
TEST_MATERIAL  = 27  # 高黏度测试材料（ρ=1800, μ=80, τ_y=80, n=0.8）
TEST_MATERIAL_2 = 28  # Transport DR 上限（mu=100, rho=1600, ys=200, fi=1.5）
MID_DR_FIXED   = 29  # DR 中值材料（rho/mu/ys/fi 取 DomainRandomization 中值）
FT_LOW_MU_NEWTON = 30  # Finetune: 低粘度牛顿流体
FT_HIGH_MU_NEWTON = 31  # Finetune: 高粘度牛顿流体
FT_YIELD_STRESS = 32  # Finetune: 屈服应力主导
FT_SHEAR_THIN = 33  # Finetune: 剪切变稀
FT_SHEAR_THICK = 34  # Finetune: 剪切增稠
GLYCEROL       = 35  # 甘油：高密度牛顿高黏液体
MAYONNAISE     = 36  # 蛋黄酱：屈服应力主导、强剪切变稀
SYRUP          = 37  # 浓糖浆：高黏度、近似牛顿流体
FIXPOS_ORACLE_FAIL = 38  # 固定位置评估失败样本 194；slip_length=0.0140723391 m
PEANUT_BUTTER  = 39  # 花生酱：屈服应力明显、强剪切变稀的 HB 等效预设
# 论文实测材料（参数见 calibrated_params.MEASURED_MATERIALS；HONEY/KETCHUP/MAYONNAISE 沿用上面的 ID）
XANTHAN_0P5    = 40  # 0.5 wt% 黄原胶水溶液
GLYCEROL_WATER_85 = 41  # 85 wt% 甘油水溶液
GLUCOSE_SYRUP  = 42  # 葡萄糖浆
CARBOPOL_0P1   = 43  # 约 0.1 wt% Carbopol 凝胶
HAND_SANITIZER_GEL = 45  # 含酒精 Carbopol 洗手液凝胶
XANTHAN_0P1    = 47  # 0.1 wt% 黄原胶水溶液
WHEAT_STARCH_35 = 48  # 35 wt% 小麦淀粉悬浮液（剪切增稠）

CUP       = 50
TANK      = 51
LADDLE    = 52
POURER    = 53
DISPENSER = 54
CONE      = 55
ROBOT     = 56
BOTTLE    = 57
PILLAR    = 58
STIRRER   = 59
PLATE     = 60
BOWL      = 61
TABLE     = 62  # 桌子（静态物体，高摩擦）
REGION    = 63  # 区域检测 mesh（不参与碰撞，仅用于 SDF 包含检测）
AGENT_CUP = 64  # Agent 杯子（摩擦力可随机化 0-1）
AGENT_CUP_TEST = 65  # Agent 杯子测试（摩擦力 0.08）

FRAME    = 100
TARGET   = 101
EFFECTOR = 102

MAT_LIQUID              = 200
MAT_PLASTO_ELASTIC      = 201
MAT_ELASTIC             = 202
MAT_RIGID               = 203
MAT_PLASTO_ELASTIC_DEMO = 204

############ material name #############
MAT_NAME = {
    WATER          : 'water',
    INVISCID_DEMO  : 'inviscid-demo',
    INVISCID_DEMO2 : 'inviscid-demo2',
    INVISCID_DEMO3 : 'inviscid-demo3',
    VISCOUS_DEMO   : 'viscous-demo',
    MILK           : 'milk',
    COFFEE         : 'coffee',
    ELASTIC        : 'elastic',
    ELASTIC_DEMO   : 'elastic-demo',
    PLASTIC_DEMO   : 'plastic-demo',
    RIGID          : 'rigid',
    RIGID_HEAVY    : 'rigid-heavy',
    RIGID_LIGHT    : 'rigid-light',
    ICECREAM       : 'ice-cream',
    ICECREAM1       : 'ice-cream1',
    MILK_VIS       : 'milk-viscous',
    COFFEE_VIS     : 'coffee-viscous',
    THICK_CREAM    : 'thick-cream',
    WATER_NEWTON   : 'water-newton',
    HONEY          : 'honey',
    KETCHUP        : 'ketchup',
    TOOTHPASTE     : 'toothpaste',
    BLOOD          : 'blood',
    PAINT          : 'paint',
    CORNSTARCH     : 'cornstarch',
    SILLY_PUTTY    : 'silly-putty',
    YOGURT         : 'yogurt',
    TEST_MATERIAL  : 'test-material',
    TEST_MATERIAL_2 : 'test-material-2',
    MID_DR_FIXED  : 'mid-dr-fixed',
    FT_LOW_MU_NEWTON : 'ft-low-mu-newton',
    FT_HIGH_MU_NEWTON : 'ft-high-mu-newton',
    FT_YIELD_STRESS : 'ft-yield-stress',
    FT_SHEAR_THIN : 'ft-shear-thin',
    FT_SHEAR_THICK : 'ft-shear-thick',
    GLYCEROL       : 'glycerol',
    MAYONNAISE     : 'mayonnaise',
    SYRUP          : 'syrup',
    FIXPOS_ORACLE_FAIL : 'fixpos-oracle-fail',
    PEANUT_BUTTER  : 'peanut-butter',
}

############ material class #############
MAT_CLASS = {
    WATER          : MAT_LIQUID,
    INVISCID_DEMO  : MAT_LIQUID,
    INVISCID_DEMO2 : MAT_LIQUID,
    INVISCID_DEMO3 : MAT_LIQUID,
    VISCOUS_DEMO   : MAT_LIQUID,
    MILK           : MAT_LIQUID,
    COFFEE         : MAT_LIQUID,
    ELASTIC        : MAT_ELASTIC,
    ELASTIC_DEMO   : MAT_ELASTIC,
    PLASTIC_DEMO   : MAT_PLASTO_ELASTIC_DEMO,
    RIGID          : MAT_RIGID,
    RIGID_HEAVY    : MAT_RIGID,
    RIGID_LIGHT    : MAT_RIGID,
    ICECREAM       : MAT_PLASTO_ELASTIC,
    ICECREAM1       : MAT_PLASTO_ELASTIC,
    MILK_VIS       : MAT_LIQUID,
    COFFEE_VIS     : MAT_LIQUID,
    THICK_CREAM    : MAT_LIQUID,
    WATER_NEWTON   : MAT_LIQUID,
    HONEY          : MAT_LIQUID,
    KETCHUP        : MAT_LIQUID,
    TOOTHPASTE     : MAT_LIQUID,
    BLOOD          : MAT_LIQUID,
    PAINT          : MAT_LIQUID,
    CORNSTARCH     : MAT_LIQUID,
    SILLY_PUTTY    : MAT_LIQUID,
    YOGURT         : MAT_LIQUID,
    TEST_MATERIAL  : MAT_LIQUID,
    TEST_MATERIAL_2 : MAT_LIQUID,
    MID_DR_FIXED  : MAT_LIQUID,
    FT_LOW_MU_NEWTON : MAT_LIQUID,
    FT_HIGH_MU_NEWTON : MAT_LIQUID,
    FT_YIELD_STRESS : MAT_LIQUID,
    FT_SHEAR_THIN : MAT_LIQUID,
    FT_SHEAR_THICK : MAT_LIQUID,
    GLYCEROL       : MAT_LIQUID,
    MAYONNAISE     : MAT_LIQUID,
    SYRUP          : MAT_LIQUID,
    FIXPOS_ORACLE_FAIL : MAT_LIQUID,
    PEANUT_BUTTER  : MAT_LIQUID,
}

############ default color #############
COLOR = {
    WATER          : (0.3, 0.8, 1.0, 0.3),
    # WATER          : (0.3, 0.8, 1.0, 0.0),
    INVISCID_DEMO  : (0.3, 0.8, 1.0, 1.0),
    INVISCID_DEMO2 : (1.0, 0.2, 0.1, 1.0),
    INVISCID_DEMO3 : (1.0, 0.2, 0.1, 1.0),
    VISCOUS_DEMO   : (1.0, 0.2, 0.1, 1.0),
    # INVISCID_DEMO  : (0.3, 0.8, 1.0, 0.0),
    # INVISCID_DEMO2 : (0.3, 0.8, 1.0, 0.0),
    # INVISCID_DEMO3 : (1.0, 0.2, 0.1, 0.2),
    # VISCOUS_DEMO   : (1.0, 0.2, 0.1, 0.2),
    MILK           : (0.9, 0.9, 0.9, 1.0),
    COFFEE         : (0.58, 0.42, 0.22, 1.0),
    # COFFEE       : (0.48, 0.32, 0.12, 0.8),
    ELASTIC        : (1.0, 1.0, 1.0, 1.0),
    ELASTIC_DEMO   : (1.0, 1.0, 1.0, 1.0),
    PLASTIC_DEMO   : (1.0, 1.0, 1.0, 1.0),
    ICECREAM       : (1.0, 1.0, 1.0, 1.0),
    ICECREAM1       : (1.0, 1.0, 1.0, 1.0),
    RIGID          : (1.0, 0.5, 0.5, 1.0),
    RIGID_HEAVY    : (1.0, 0.5, 0.5, 1.0),
    RIGID_LIGHT    : (1.0, 0.5, 0.5, 1.0),
    MILK_VIS       : (0.9, 0.9, 0.9, 1.0),
    COFFEE_VIS     : (0.58, 0.42, 0.22, 1.0),
    THICK_CREAM    : (0.95, 0.95, 0.9, 1.0),  # 浅奶油色
    WATER_NEWTON   : (0.2, 0.5, 0.9, 0.0),   # 蓝色（水）
    HONEY          : (0.88, 0.48, 0.06, 0.65), # 琥珀色蜂蜜，偏暖且保留通透感
    KETCHUP        : (0.9, 0.1, 0.1, 1.0),   # 红色（番茄酱）
    TOOTHPASTE     : (0.95, 0.95, 1.0, 1.0), # 白色（牙膏）
    BLOOD          : (0.6, 0.1, 0.1, 1.0),   # 深红色（血液）
    PAINT          : (0.9, 0.7, 0.1, 1.0),   # 黄色（油漆）
    CORNSTARCH     : (1.0, 1.0, 0.9, 1.0),   # 浅黄色（玉米淀粉）
    SILLY_PUTTY    : (0.8, 0.6, 0.9, 1.0),   # 紫色（橡皮泥）
    YOGURT         : (1.0, 0.98, 0.9, 1.0),  # 乳白色（酸奶）
    TEST_MATERIAL  : (0.8, 0.4, 0.2, 0.8),  # 棕橙色（测试材料）
    TEST_MATERIAL_2 : (0.6, 0.3, 0.5, 0.8),  # 紫棕色（测试材料2）
    MID_DR_FIXED  : (0.25, 0.75, 0.45, 0.9),  # 绿色（DR 中值材料）
    FT_LOW_MU_NEWTON : (0.2, 0.6, 1.0, 0.9),
    FT_HIGH_MU_NEWTON : (0.95, 0.55, 0.15, 0.9),
    FT_YIELD_STRESS : (0.85, 0.2, 0.2, 0.9),
    FT_SHEAR_THIN : (0.2, 0.75, 0.45, 0.9),
    FT_SHEAR_THICK : (0.65, 0.45, 0.9, 0.9),
    GLYCEROL       : (0.65, 0.85, 0.95, 0.85),
    MAYONNAISE     : (0.98, 0.92, 0.55, 1.0),
    SYRUP          : (0.75, 0.30, 0.05, 0.85),
    FIXPOS_ORACLE_FAIL : (0.1, 0.8, 0.3, 1.0),
    PEANUT_BUTTER  : (0.72, 0.42, 0.16, 1.0),

    CUP       : (0.9, 0.9, 0.9, 1.0),
    TANK      : (0.70, 0.95, 0.96, 0.6),
    BOWL      : (0.78, 0.56, 0.12, 1.0),
    LADDLE    : (1.0, 1.0, 1.0, 1.0),
    POURER    : (1.0, 1.0, 1.0, 1.0),
    DISPENSER : (1.0, 1.0, 1.0, 1.0),
    CONE      : (0.645, 0.474, 0.303, 1.0),
    ROBOT     : (1.0, 1.0, 1.0, 1.0),
    BOTTLE    : (0.70, 0.95, 0.96, 0.3),  # 玻璃杯：透明效果（alpha=0.3，值越小越透明，0.0完全透明，1.0完全不透明）
    PILLAR    : (1.0, 1.0, 1.0, 1.0),
    STIRRER   : (1.0, 1.0, 1.0, 1.0),
    PLATE     : (1.0, 1.0, 1.0, 1.0),
    TABLE     : (0.55, 0.35, 0.20, 1.0),  # 木色（棕色）
    REGION    : (0.2, 0.9, 0.2, 0.3),  # 半透明绿色（区域可视化）
    AGENT_CUP : (0.70, 0.95, 0.96, 0.3),  # Agent 杯子：透明效果（与 BOTTLE 相同）
    AGENT_CUP_TEST : (0.70, 0.95, 0.96, 0.3),  # Agent 杯子测试：透明效果

    FRAME    : (1.0, 0.2, 0.2, 1.0),
    TARGET   : (0.2, 0.9, 0.2, 0.4),
    EFFECTOR : (1.0, 0.0, 0.0, 1.0),
}


############ properties #############
FRICTION = {
    CUP       : 0.5,
    TANK      : 0.5,
    BOWL      : 0.0,
    LADDLE    : 0.1,
    CONE      : 8.0,
    BOTTLE    : 0.5,   # 静态目标杯子，摩擦力固定为 0.5
    PILLAR    : 0.0,
    STIRRER   : 8.0,
    PLATE     : 0.1,
    TABLE     : 0.5,   # 桌子，高摩擦系数（防止材料滑动）
    REGION    : 0.0,   # 区域检测 mesh，不参与碰撞
    AGENT_CUP : 0.5,   # Agent 杯子，默认 0.5，可通过 Domain Randomization 随机化 (0-1)
    AGENT_CUP_TEST : 0.08,  # Agent 杯子测试，摩擦力 0.08
}

# MU: 动力粘度 (Pa·s) - 真实 SI 单位
# 
# 对于液体材料，MU 是真实的动力粘度 (Pa·s)，与物理参考值对应：
#   - 水:    0.001 Pa·s (1 mPa·s)
#   - 牛奶:  0.002 Pa·s (2 mPa·s)
#   - 蜂蜜:  2-10 Pa·s (室温)
#   - 番茄酱: 50-100 Pa·s
#
# 在 mpm_simulator.py 中，会自动进行 mu/dt 缩放以匹配 MPM 应力公式：
#   stress_final ∝ dt × (mu/dt) = mu  ✓ 与真实粘度匹配
#
# 对于非牛顿流体，MU 是 Herschel-Bulkley 模型中的稠度系数 K (Pa·s^n)
# 对于固体材料，MU 是剪切模量 μ = E/(2(1+ν)) (Pa)
#
MU = {
    # MAT_LIQUID materials - 真实 SI 动力粘度 (Pa·s)
    WATER          : 0.001,     # 水 ~1 mPa·s (室温)
    INVISCID_DEMO  : 0.0,       # 无粘度演示（理想流体）
    INVISCID_DEMO2 : 0.0,       # 无粘度演示2
    INVISCID_DEMO3 : 0.0,       # 无粘度演示3
    VISCOUS_DEMO   : 10.0,      # 高粘度演示
    MILK           : 0.002,     # 牛奶 ~2 mPa·s
    COFFEE         : 0.002,     # 咖啡 ~2 mPa·s
    MILK_VIS       : 0.5,       # 粘性牛奶 ~500 mPa·s
    COFFEE_VIS     : 0.5,       # 粘性咖啡 ~500 mPa·s
    THICK_CREAM    : 2.0,       # 稠奶油 ~2 Pa·s（非牛顿，剪切变稀）
    WATER_NEWTON   : 0.001,     # 牛顿流体水 ~1 mPa·s
    HONEY          : 5.7970,    # 蜂蜜拟合 HB 稠度系数 K (Pa·s^n)
    KETCHUP        : 50.0,      # 番茄酱 50-100 Pa·s（剪切变稀+屈服应力）
    TOOTHPASTE     : 100.0,     # 牙膏 ~100 Pa·s（剪切变稀+屈服应力）
    BLOOD          : 0.004,     # 血液 3-4 mPa·s（剪切变稀）
    PAINT          : 200,       # 油漆的高黏度等效值；不作为当前 DR 范围样本
    CORNSTARCH     : 5.0,       # 玉米淀粉浆 ~5 Pa·s 基础（剪切增稠）
    SILLY_PUTTY    : 50.0,      # 橡皮泥 ~50 Pa·s 基础（剪切增稠）
    YOGURT         : 10.0,      # 酸奶 5-20 Pa·s（剪切变稀+屈服应力）
    TEST_MATERIAL  : 100.0,    # 高黏度测试值，位于当前 mu_range=(0.001, 100)
    TEST_MATERIAL_2 : 100.0,     # Transport mu_range 上限
    MID_DR_FIXED  : 0.31622776,  # 当前范围几何中值 sqrt(0.001*100)
    FT_LOW_MU_NEWTON : 0.001,     # DR 下界，低粘度牛顿流体
    FT_HIGH_MU_NEWTON : 100.0,    # 当前 DR 上界，高粘度牛顿流体
    FT_YIELD_STRESS : 0.31622776, # 中值粘度，仅改变屈服应力
    FT_SHEAR_THIN : 10.0,         # 中高稠度，突出 n<1
    FT_SHEAR_THICK : 0.31622776,  # 中值粘度，突出 n>1
    GLYCEROL       : 1.4,       # 甘油约 1.4 Pa·s，近似牛顿流体
    MAYONNAISE     : 30.0,      # 蛋黄酱的 HB 等效稠度
    SYRUP          : 8.0,       # 浓糖浆的代表性黏度（配方/温度相关）
    FIXPOS_ORACLE_FAIL : 0.0055116741,
    PEANUT_BUTTER  : 25.0,      # 代表性 HB 稠度；实际值随配方和温度变化
    # 非液体材料 - 剪切模量 μ = E/(2(1+ν)) (Pa)
    ELASTIC        : 416666.67, # μ = E/(2(1+ν)) = 1e6/(2*1.2) Pa
    ELASTIC_DEMO   : 4166.67,   # 软弹性体 E=1e4 Pa
    PLASTIC_DEMO   : 133333.33, # 塑性体
    ICECREAM       : 416666.67, # 冰淇淋
    ICECREAM1      : 180555.56, # 软冰淇淋
    RIGID          : 416666.67, # 刚体
    RIGID_HEAVY    : 416666.67, # 重刚体
    RIGID_LIGHT    : 416666.67, # 轻刚体
}

# LAMDA: 第一拉梅参数 λ (Pa)
# λ = E * ν / ((1+ν) * (1-2ν))
# 对于液体，λ 近似等于体积模量 K (incompressibility)
# 单位: Pa (SI单位)
LAMDA = {
    # 液体材料 - 使用体积模量 (水 K ≈ 2.2 GPa，但为仿真稳定性降低)
    WATER          : 1.0e5,     # 水的有效体积模量 (降低以保证稳定性)
    INVISCID_DEMO  : 1.0e5,
    INVISCID_DEMO2 : 1.0e5,
    INVISCID_DEMO3 : 1.0e5,
    VISCOUS_DEMO   : 1.0e5,
    MILK           : 1.0e5,
    COFFEE         : 1.0e5,
    MILK_VIS       : 1.0e5,
    COFFEE_VIS     : 1.0e5,
    THICK_CREAM    : 1.0e5,
    WATER_NEWTON   : 1.0e5,
    HONEY          : 1.0e5,
    KETCHUP        : 1.0e5,
    TOOTHPASTE     : 1.0e5,
    BLOOD          : 1.0e5,
    PAINT          : 1.0e5,
    CORNSTARCH     : 1.0e5,
    SILLY_PUTTY    : 1.0e5,
    YOGURT         : 1.0e5,
    TEST_MATERIAL  : 1.0e5,
    TEST_MATERIAL_2 : 1.0e5,
    MID_DR_FIXED  : 1.0e5,
    FT_LOW_MU_NEWTON : 1.0e5,
    FT_HIGH_MU_NEWTON : 1.0e5,
    FT_YIELD_STRESS : 1.0e5,
    FT_SHEAR_THIN : 1.0e5,
    FT_SHEAR_THICK : 1.0e5,
    GLYCEROL       : 1.0e5,
    MAYONNAISE     : 1.0e5,
    SYRUP          : 1.0e5,
    FIXPOS_ORACLE_FAIL : 1.0e5,
    PEANUT_BUTTER  : 1.0e5,
    # 固体材料 - λ = E*ν/((1+ν)*(1-2ν)), 默认 E=1e6 Pa, ν=0.2
    ELASTIC        : 277777.78, # λ = 1e6*0.2/(1.2*0.6) Pa
    ELASTIC_DEMO   : 2777.78,   # 软弹性体 E=1e4 Pa
    PLASTIC_DEMO   : 277777.78,
    ICECREAM       : 277777.78,
    ICECREAM1      : 277777.78,
    RIGID          : 277777.78,
    RIGID_HEAVY    : 277777.78,
    RIGID_LIGHT    : 277777.78,
}

# E: 杨氏模量 (Pa) - SI单位
# E = 2μ(1+ν) = 3K(1-2ν)
E = {
    # 液体材料 - 体积模量为主，E 从 K 和 ν 推导
    WATER          : 2.0e5,     # 有效杨氏模量 (仿真用)
    INVISCID_DEMO  : 2.0e5,
    INVISCID_DEMO2 : 2.0e5,
    INVISCID_DEMO3 : 2.0e5,
    VISCOUS_DEMO   : 2.0e5,
    MILK           : 2.0e5,
    COFFEE         : 2.0e5,
    MILK_VIS       : 2.0e5,
    COFFEE_VIS     : 2.0e5,
    THICK_CREAM    : 2.0e5,
    WATER_NEWTON   : 2.0e5,
    HONEY          : 2.0e5,
    KETCHUP        : 2.0e5,
    TOOTHPASTE     : 2.0e5,
    BLOOD          : 2.0e5,
    PAINT          : 2.0e5,
    CORNSTARCH     : 2.0e5,
    SILLY_PUTTY    : 2.0e5,
    YOGURT         : 2.0e5,
    TEST_MATERIAL  : 2.0e5,
    TEST_MATERIAL_2 : 2.0e5,
    MID_DR_FIXED  : 2.0e5,
    FT_LOW_MU_NEWTON : 2.0e5,
    FT_HIGH_MU_NEWTON : 2.0e5,
    FT_YIELD_STRESS : 2.0e5,
    FT_SHEAR_THIN : 2.0e5,
    FT_SHEAR_THICK : 2.0e5,
    GLYCEROL       : 2.0e5,
    MAYONNAISE     : 2.0e5,
    SYRUP          : 2.0e5,
    FIXPOS_ORACLE_FAIL : 2.0e5,
    PEANUT_BUTTER  : 2.0e5,
    # 固体材料
    ELASTIC        : 1.0e6,     # 弹性体 1 MPa
    ELASTIC_DEMO   : 1.0e4,     # 软弹性体 10 kPa
    PLASTIC_DEMO   : 1.0e6,
    ICECREAM       : 1.0e6,
    ICECREAM1      : 1.0e6,
    RIGID          : 1.0e6,
    RIGID_HEAVY    : 1.0e6,
    RIGID_LIGHT    : 1.0e6,
}

# NU: 泊松比 (无量纲)
# 液体: ν → 0.5 (不可压缩)
# 固体: 典型值 0.2-0.4
NU = {
    # 液体材料 - 近似不可压缩
    WATER          : 0.45,      # 接近不可压缩，但避免数值奇异
    INVISCID_DEMO  : 0.45,
    INVISCID_DEMO2 : 0.45,
    INVISCID_DEMO3 : 0.45,
    VISCOUS_DEMO   : 0.45,
    MILK           : 0.45,
    COFFEE         : 0.45,
    MILK_VIS       : 0.45,
    COFFEE_VIS     : 0.45,
    THICK_CREAM    : 0.45,
    WATER_NEWTON   : 0.45,
    HONEY          : 0.45,
    KETCHUP        : 0.45,
    TOOTHPASTE     : 0.45,
    BLOOD          : 0.45,
    PAINT          : 0.45,
    CORNSTARCH     : 0.45,
    SILLY_PUTTY    : 0.45,
    YOGURT         : 0.45,
    TEST_MATERIAL  : 0.45,
    TEST_MATERIAL_2 : 0.45,
    MID_DR_FIXED  : 0.45,
    FT_LOW_MU_NEWTON : 0.45,
    FT_HIGH_MU_NEWTON : 0.45,
    FT_YIELD_STRESS : 0.45,
    FT_SHEAR_THIN : 0.45,
    FT_SHEAR_THICK : 0.45,
    GLYCEROL       : 0.45,
    MAYONNAISE     : 0.45,
    SYRUP          : 0.45,
    FIXPOS_ORACLE_FAIL : 0.45,
    PEANUT_BUTTER  : 0.45,
    # 固体材料
    ELASTIC        : 0.2,       # 典型弹性体
    ELASTIC_DEMO   : 0.2,
    PLASTIC_DEMO   : 0.2,
    ICECREAM       : 0.2,
    ICECREAM1      : 0.2,
    RIGID          : 0.2,
    RIGID_HEAVY    : 0.2,
    RIGID_LIGHT    : 0.2,
}

# RHO: 密度 (kg/m³) - SI单位
RHO = {
    WATER          : 1000.0,    # 水 1000 kg/m³
    INVISCID_DEMO  : 5000.0,    # 演示用高密度
    INVISCID_DEMO2 : 1000.0,
    INVISCID_DEMO3 : 3000.0,
    VISCOUS_DEMO   : 5000.0,
    MILK           : 1030.0,    # 牛奶 ~1030 kg/m³
    COFFEE         : 1000.0,    # 咖啡 ~1000 kg/m³
    MILK_VIS       : 1030.0,
    COFFEE_VIS     : 1000.0,
    THICK_CREAM    : 800.0,     # 奶油泡沫，较轻
    WATER_NEWTON   : 1000.0,    # 水
    HONEY          : 1497.667,    # 蜂蜜 ~1400 kg/m³
    KETCHUP        : 1100.0,    # 番茄酱 ~1100 kg/m³
    TOOTHPASTE     : 1200.0,    # 牙膏 ~1200 kg/m³
    BLOOD          : 1050.0,    # 血液 ~1050 kg/m³
    PAINT          : 1000.0,    # 油漆的简化密度
    CORNSTARCH     : 1100.0,    # 玉米淀粉浆 ~1100 kg/m³
    SILLY_PUTTY    : 1200.0,    # 橡皮泥 ~1200 kg/m³
    YOGURT         : 1050.0,    # 酸奶 ~1050 kg/m³
    TEST_MATERIAL  : 800.0,    # 位于当前 rho_range=(1000, 2000)
    TEST_MATERIAL_2 : 1600.0,    # Transport rho_range 上限
    MID_DR_FIXED  : 1500.0,    # 线性中值 (1000~2000)
    FT_LOW_MU_NEWTON : 1500.0,
    FT_HIGH_MU_NEWTON : 1500.0,
    FT_YIELD_STRESS : 1500.0,
    FT_SHEAR_THIN : 1500.0,
    FT_SHEAR_THICK : 1500.0,
    GLYCEROL       : 1260.0,
    MAYONNAISE     : 1050.0,
    SYRUP          : 1350.0,
    FIXPOS_ORACLE_FAIL : 1008.43317,
    PEANUT_BUTTER  : 1100.0,    # 奶油型花生酱的代表性密度
    ELASTIC        : 1000.0,    # 弹性体
    ELASTIC_DEMO   : 1000.0,
    PLASTIC_DEMO   : 1000.0,
    ICECREAM       : 500.0,     # 冰淇淋（含气泡）
    ICECREAM1      : 500.0,
    RIGID          : 1000.0,    # 刚体
    RIGID_HEAVY    : 10000.0,   # 重刚体
    RIGID_LIGHT    : 500.0,     # 轻刚体
}

############ Herschel-Bulkley parameters #############
# Herschel-Bulkley 模型: τ = τ_y + K * γ̇^n
# 其中: τ_y = 屈服应力 (Pa), K = MU (稠度系数, Pa·s^n), n = FLOW_INDEX
# 当 n=1, τ_y=0 时退化为牛顿流体: τ = μ * γ̇

# Yield stress (τ_y): 屈服应力 (Pa)，当剪切应力小于此值时材料表现为固体
YIELD_STRESS = {
    WATER          : 0.0,
    INVISCID_DEMO  : 0.0,
    INVISCID_DEMO2 : 0.0,
    INVISCID_DEMO3 : 0.0,
    VISCOUS_DEMO   : 0.0,
    MILK           : 0.0,
    COFFEE         : 0.0,
    MILK_VIS       : 0.0,
    COFFEE_VIS     : 0.0,
    THICK_CREAM    : 15.0,  # 屈服应力：材料需要一定剪切应力才能流动（模拟粘稠奶泡）
    WATER_NEWTON   : 0.0,   # 屈服应力：牛顿流体，无屈服应力
    HONEY          : 0.00615,   # 蜂蜜拟合 HB 屈服应力 τ_y (Pa)
    KETCHUP        : 20.0,  # 屈服应力：番茄酱，有屈服应力（需要挤压才能流动）
    TOOTHPASTE     : 100.0,  # 屈服应力：牙膏，有屈服应力
    BLOOD          : 5.0,   # 屈服应力：血液，轻微屈服应力
    PAINT          : 200.0,  # 油漆的高屈服应力等效值
    CORNSTARCH     : 0.0,   # 屈服应力：玉米淀粉，无屈服应力（纯剪切增稠）
    SILLY_PUTTY    : 0.0,   # 屈服应力：橡皮泥，无屈服应力（纯剪切增稠）
    YOGURT         : 12.0,  # 屈服应力：酸奶，有屈服应力
    TEST_MATERIAL  : 0.0,  # 位于当前 yield_stress_range=(0, 100)
    TEST_MATERIAL_2 : 200.0,  # Transport yield_stress_range 上限
    MID_DR_FIXED  : 62.5,  # 当前范围线性中值 (0~125)
    FT_LOW_MU_NEWTON : 0.0,
    FT_HIGH_MU_NEWTON : 0.0,
    FT_YIELD_STRESS : 125.0,
    FT_SHEAR_THIN : 100.0,
    FT_SHEAR_THICK : 0.0,
    GLYCEROL       : 0.0,
    MAYONNAISE     : 45.0,
    SYRUP          : 0.0,
    FIXPOS_ORACLE_FAIL : 100.587051,
    PEANUT_BUTTER  : 40.0,      # 代表性屈服应力；实际值随配方变化
    ELASTIC        : 0.0,
    ELASTIC_DEMO   : 0.0,
    PLASTIC_DEMO   : 0.0,
    ICECREAM       : 0.0,
    ICECREAM1       : 0.0,
    RIGID          : 0.0,
    RIGID_HEAVY    : 0.0,
    RIGID_LIGHT    : 0.0,
}

# Flow index (n): 流动指数
# n = 1: 牛顿流体
# n < 1: 剪切变稀 (pseudoplastic)
# n > 1: 剪切增稠 (dilatant)
FLOW_INDEX = {
    WATER          : 1.0,      # 牛顿流体
    INVISCID_DEMO  : 1.0,
    INVISCID_DEMO2 : 1.0,
    INVISCID_DEMO3 : 1.0,
    VISCOUS_DEMO   : 1.0,      # 牛顿流体（高粘度）
    MILK           : 1.0,
    COFFEE         : 1.0,
    MILK_VIS       : 1.0,
    COFFEE_VIS     : 1.0,
    THICK_CREAM    : 0.65,    # 流动指数 < 1：剪切变稀，搅拌时变稀（模拟奶泡特性）
    WATER_NEWTON   : 1.0,    # 流动指数 = 1：牛顿流体（恒定粘度）
    HONEY          : 0.98290,    # 蜂蜜拟合 HB 流动指数 n
    KETCHUP        : 0.3,    # 文献常见的强剪切变稀等效值；超出当前 DR n 范围
    TOOTHPASTE     : 0.4,    # 文献常见的剪切变稀等效值；超出当前 DR n 范围
    BLOOD          : 0.7,    # 流动指数 < 1：剪切变稀（n=0.7，轻微剪切变稀）
    PAINT          : 1.2,    # 油漆的简化剪切增稠/结构效应等效值
    CORNSTARCH     : 1.5,    # 浓淀粉浆的剪切增稠；超出当前 DR n 范围
    SILLY_PUTTY    : 1.3,    # 橡皮泥的剪切增稠等效值；超出当前 DR n 范围
    YOGURT         : 0.6,    # 流动指数 < 1：剪切变稀（n=0.6）
    TEST_MATERIAL  : 0.25,   # 位于当前 flow_index_range=(0.5, 1.1)，剪切变稀
    TEST_MATERIAL_2 : 1.5,    # Transport flow_index_range 上限
    MID_DR_FIXED  : 0.8,    # 线性中值 (0.5~1.1)
    FT_LOW_MU_NEWTON : 1.0,
    FT_HIGH_MU_NEWTON : 1.0,
    FT_YIELD_STRESS : 1.0,
    FT_SHEAR_THIN : 0.5,
    FT_SHEAR_THICK : 1.1,
    GLYCEROL       : 1.0,
    MAYONNAISE     : 0.5,    # 范围兼容的代表性 HB 等效值，不是配方唯一真值
    SYRUP          : 1.0,
    FIXPOS_ORACLE_FAIL : 0.385276824,
    PEANUT_BUTTER  : 0.45,      # 强剪切变稀的代表性流动指数
    ELASTIC        : 1.0,
    ELASTIC_DEMO   : 1.0,
    PLASTIC_DEMO   : 1.0,
    ICECREAM       : 1.0,
    ICECREAM1       : 1.0,
    RIGID          : 1.0,
    RIGID_HEAVY    : 1.0,
    RIGID_LIGHT    : 1.0,
}

############ 论文实测材料 #############
# 新增 ID 的名称、颜色、类别与（仿真用）弹性参数；弹性参数与水相同，不是流变数据。
_MEASURED_NEW = {
    XANTHAN_0P5: ('xanthan-0.5wt', (0.95, 0.95, 0.85, 0.9)),
    GLYCEROL_WATER_85: ('glycerol-water-85wt', (0.75, 0.9, 1.0, 0.7)),
    GLUCOSE_SYRUP: ('glucose-syrup', (0.95, 0.65, 0.15, 0.85)),
    CARBOPOL_0P1: ('carbopol-0.1wt', (0.65, 0.9, 1.0, 0.65)),
    HAND_SANITIZER_GEL: ('hand-sanitizer-gel', (0.55, 0.85, 1.0, 0.55)),
    XANTHAN_0P1: ('xanthan-0.1wt', (0.95, 0.95, 0.88, 0.6)),
    WHEAT_STARCH_35: ('wheat-starch-35wt', (0.98, 0.96, 0.88, 1.0)),
}
for _mat, (_name, _color) in _MEASURED_NEW.items():
    MAT_NAME[_mat] = _name
    MAT_CLASS[_mat] = MAT_LIQUID
    COLOR[_mat] = _color
    LAMDA[_mat] = LAMDA[WATER]
    E[_mat] = E[WATER]
    NU[_mat] = NU[WATER]
del _mat, _name, _color

# 符号名 -> 材料 ID，供命令行 --material 选择论文的 11 种实测材料
LIQUID_BY_SYMBOL = {
    "WATER": WATER, "GLYCEROL_WATER_85": GLYCEROL_WATER_85, "HONEY": HONEY, "GLUCOSE_SYRUP": GLUCOSE_SYRUP,
    "XANTHAN_0P1": XANTHAN_0P1, "XANTHAN_0P5": XANTHAN_0P5, "CARBOPOL_0P1": CARBOPOL_0P1,
    "HAND_SANITIZER_GEL": HAND_SANITIZER_GEL, "KETCHUP": KETCHUP,
    "MAYONNAISE": MAYONNAISE, "WHEAT_STARCH_35": WHEAT_STARCH_35,
}

# SLIP_LENGTH: 容器壁 Navier 滑移长度 λ (m)，倒料探针反推。指定 --material 且 sampling_method=fixed
# 时自动使用；--slip-length 显式覆盖优先。
SLIP_LENGTH = {}

from .calibrated_params import register_measured_materials as _register_measured_materials

# WATER 是两个任务的 body 材料，RHO[WATER] 是 DR 质量缩放的基准，保持原值（1000 kg/m^3），
# 不写入实测水（998 kg/m^3，其余参数相同）。
_register_measured_materials(globals(), skip=("WATER",))
del _register_measured_materials

############ dtype #############
import numpy as np
import torch
from rheo.taichi_compat import ti  # 使用兼容层
dprecision = 32
# dprecision = 64
DTYPE_TI = eval(f'ti.f{dprecision}')
DTYPE_NP = eval(f'np.float{dprecision}')
DTYPE_TC = eval(f'torch.float{dprecision}')

EPS = 1e-12

############ misc #############
NOWHERE = [-100.0, -100.0, -100.0]
