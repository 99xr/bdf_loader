# import numpy as np
# import tensorflow as tf
# from tensorflow.keras import layers, Model, regularizers
# from sklearn.model_selection import TimeSeriesSplit
# from sklearn.metrics import mean_squared_error
# from scipy.stats import pearsonr
# from sklearn.preprocessing import StandardScaler
# import matplotlib.pyplot as plt
#
# # ======================= 1. 加载数据 =======================
# data = np.load(r'D:\new_project\PythonProject_Microport\lfp_raw_for_tcn.npz')
# X = data['X']  # (147500, 96)
# y = data['y']  # (147500, 2)
# print(f"X shape: {X.shape}, y shape: {y.shape}")
#
# # ======================= 2. 超参数（参考论文） =======================
# TIMESTEPS = 256  # TCN 输入序列长度（论文中 # of timesteps = 256）
# N_FILTERS = 48  # 每个残差块的滤波器数量（论文优化值）
# KERNEL_SIZE = 4  # 卷积核大小
# DILATIONS = [1, 2, 4, 8, 16, 32, 64, 128]  # 8 个残差块的扩张率（论文 8 个块）
# DROPOUT_RATE = 0.3
# LEARNING_RATE = 0.0015
# BATCH_SIZE = 64
# EPOCHS = 60
# N_SPLITS = 10
#
#
# # ======================= 3. 构建 TCN 模型 =======================
# def residual_block(x, filters, kernel_size, dilation_rate, dropout_rate):
#     """残差块：两层空洞因果卷积 + 跳跃连接"""
#     shortcut = x
#     # 第一层
#     out = layers.Conv1D(filters=filters, kernel_size=kernel_size, dilation_rate=dilation_rate,
#                         padding='causal', activation='relu')(x)
#     out = layers.BatchNormalization()(out)
#     out = layers.Dropout(dropout_rate)(out)
#     # 第二层
#     out = layers.Conv1D(filters=filters, kernel_size=kernel_size, dilation_rate=dilation_rate,
#                         padding='causal', activation='relu')(out)
#     out = layers.BatchNormalization()(out)
#     out = layers.Dropout(dropout_rate)(out)
#     # 跳跃连接：如果维度不匹配，加 1x1 卷积
#     if x.shape[-1] != filters:
#         shortcut = layers.Conv1D(filters=filters, kernel_size=1, padding='same')(x)
#     return layers.Add()([shortcut, out])
#
#
# def build_tcn(input_shape, timesteps, filters, kernel_size, dilations, dropout_rate):
#     inputs = layers.Input(shape=(timesteps, input_shape[-1]))
#     x = inputs
#     for d in dilations:
#         x = residual_block(x, filters, kernel_size, d, dropout_rate)
#     # 全局平均池化（或取最后一个时间步）
#     # 论文中取最后一个时间步的输出进行预测
#     x = layers.Lambda(lambda t: t[:, -1, :])(x)  # (batch, filters)
#     outputs = layers.Dense(2, activation='linear')(x)
#     model = Model(inputs, outputs)
#     return model
#
#
# # ======================= 4. 交叉验证 =======================
# tscv = TimeSeriesSplit(n_splits=N_SPLITS, test_size=None, gap=0)
# cv_rmse, cv_corr = [], []
#
# for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
#     print(f"\n===== Fold {fold + 1}/{N_SPLITS} =====")
#     # 从训练集中再划出验证集（最后 10%）
#     split_val = int(0.9 * len(train_idx))
#     train_idx_fold = train_idx[:split_val]
#     val_idx_fold = train_idx[split_val:]
#
#     X_train_fold = X[train_idx_fold]
#     y_train_fold = y[train_idx_fold]
#     X_val_fold = X[val_idx_fold]
#     y_val_fold = y[val_idx_fold]
#     X_test_fold = X[test_idx]
#     y_test_fold = y[test_idx]
#
#     # --- 归一化（基于训练集）---
#     scaler_X = StandardScaler()
#     X_train_flat = X_train_fold.reshape(-1, X_train_fold.shape[-1])
#     scaler_X.fit(X_train_flat)
#     X_train_norm = scaler_X.transform(X_train_flat).reshape(X_train_fold.shape)
#     X_val_norm = scaler_X.transform(X_val_fold.reshape(-1, X_val_fold.shape[-1])).reshape(X_val_fold.shape)
#     X_test_norm = scaler_X.transform(X_test_fold.reshape(-1, X_test_fold.shape[-1])).reshape(X_test_fold.shape)
#
#     scaler_y = StandardScaler()
#     scaler_y.fit(y_train_fold)
#     y_train_norm = scaler_y.transform(y_train_fold)
#     y_val_norm = scaler_y.transform(y_val_fold)
#     y_test_norm = scaler_y.transform(y_test_fold)
#
#
#     # --- 构造 TCN 需要的序列样本（长度 TIMESTEPS）---
#     def create_sequences(X, y, timesteps):
#         X_seq, y_seq = [], []
#         for i in range(len(X) - timesteps + 1):
#             X_seq.append(X[i:i + timesteps])
#             y_seq.append(y[i + timesteps - 1])
#         return np.array(X_seq), np.array(y_seq)
#
#
#     X_train_seq, y_train_seq = create_sequences(X_train_norm, y_train_norm, TIMESTEPS)
#     X_val_seq, y_val_seq = create_sequences(X_val_norm, y_val_norm, TIMESTEPS)
#     X_test_seq, y_test_seq = create_sequences(X_test_norm, y_test_norm, TIMESTEPS)
#
#     print(f"训练样本数: {X_train_seq.shape[0]}, 验证: {X_val_seq.shape[0]}, 测试: {X_test_seq.shape[0]}")
#
#     # --- 构建模型 ---
#     model = build_tcn(input_shape=(TIMESTEPS, X.shape[-1]),
#                       timesteps=TIMESTEPS,
#                       filters=N_FILTERS,
#                       kernel_size=KERNEL_SIZE,
#                       dilations=DILATIONS,
#                       dropout_rate=DROPOUT_RATE)
#     model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
#                   loss='mse', metrics=['mae'])
#
#     # --- 回调 ---
#     callbacks = [
#         tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
#         tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)
#     ]
#
#     # --- 训练 ---
#     history = model.fit(X_train_seq, y_train_seq,
#                         batch_size=BATCH_SIZE,
#                         epochs=EPOCHS,
#                         validation_data=(X_val_seq, y_val_seq),
#                         callbacks=callbacks,
#                         verbose=1)
#
#     # --- 测试 ---
#     y_pred_norm = model.predict(X_test_seq)
#     y_pred = scaler_y.inverse_transform(y_pred_norm)
#     y_test = scaler_y.inverse_transform(y_test_seq)
#
#     # 计算指标
#     rmse_x = np.sqrt(mean_squared_error(y_test[:, 0], y_pred[:, 0]))
#     rmse_y = np.sqrt(mean_squared_error(y_test[:, 1], y_pred[:, 1]))
#     corr_x = pearsonr(y_test[:, 0], y_pred[:, 0])[0]
#     corr_y = pearsonr(y_test[:, 1], y_pred[:, 1])[0]
#     avg_rmse = (rmse_x + rmse_y) / 2
#     avg_corr = (corr_x + corr_y) / 2
#     cv_rmse.append(avg_rmse)
#     cv_corr.append(avg_corr)
#
#     print(f"  RMSE: vx={rmse_x:.2f}, vy={rmse_y:.2f}, avg={avg_rmse:.2f} mm/s")
#     print(f"  Corr: vx={corr_x:.4f}, vy={corr_y:.4f}, avg={avg_corr:.4f}")
#
# # ======================= 5. 汇总结果 =======================
# print("\n===== 10折交叉验证结果 =====")
# print(f"平均 RMSE: {np.mean(cv_rmse):.2f} ± {np.std(cv_rmse):.2f} mm/s")
# print(f"平均 Correlation: {np.mean(cv_corr):.4f} ± {np.std(cv_corr):.4f}")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ======================= 1. 加载数据 =======================
data = np.load(r'D:\new_project\PythonProject_Microport\lfp_raw_for_tcn.npz')
X = data['X']   # (147500, 96)
y = data['y']   # (147500, 2)
N = 50000
X = X[:N, :]   # 形状 (50000, 96)
y = y[:N, :]   # 形状 (50000, 2)
print(f"X shape: {X.shape}, y shape: {y.shape}")

# ======================= 2. 超参数 =======================
TIMESTEPS = 256
N_FILTERS = 48
KERNEL_SIZE = 4
DILATIONS = [1, 2, 4, 8, 16, 32, 64, 128]
DROPOUT_RATE = 0.3
LEARNING_RATE = 0.0015
BATCH_SIZE = 64
EPOCHS = 60
TRAIN_RATIO = 0.8   # 训练集比例

# ======================= 3. 构建 TCN 模型（与之前相同）=======================
def residual_block(x, filters, kernel_size, dilation_rate, dropout_rate):
    shortcut = x
    out = layers.Conv1D(filters=filters, kernel_size=kernel_size, dilation_rate=dilation_rate,
                        padding='causal', activation='relu')(x)
    out = layers.BatchNormalization()(out)
    out = layers.Dropout(dropout_rate)(out)
    out = layers.Conv1D(filters=filters, kernel_size=kernel_size, dilation_rate=dilation_rate,
                        padding='causal', activation='relu')(out)
    out = layers.BatchNormalization()(out)
    out = layers.Dropout(dropout_rate)(out)
    if x.shape[-1] != filters:
        shortcut = layers.Conv1D(filters=filters, kernel_size=1, padding='same')(x)
    return layers.Add()([shortcut, out])

def build_tcn(input_shape, timesteps, filters, kernel_size, dilations, dropout_rate):
    inputs = layers.Input(shape=(timesteps, input_shape[-1]))
    x = inputs
    for d in dilations:
        x = residual_block(x, filters, kernel_size, d, dropout_rate)
    x = layers.Lambda(lambda t: t[:, -1, :])(x)
    outputs = layers.Dense(2, activation='linear')(x)
    model = tf.keras.Model(inputs, outputs)
    return model

# ======================= 4. 创建序列样本 =======================
def create_sequences(X, y, timesteps):
    X_seq, y_seq = [], []
    for i in range(len(X) - timesteps + 1):
        X_seq.append(X[i:i+timesteps])
        y_seq.append(y[i+timesteps-1])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X, y, TIMESTEPS)
print(f"序列样本数: {X_seq.shape[0]}")

# ======================= 5. 划分训练/测试集（保持时间顺序）=======================
split_idx = int(TRAIN_RATIO * len(X_seq))
X_train, X_test = X_seq[:split_idx], X_seq[split_idx:]
y_train, y_test = y_seq[:split_idx], y_seq[split_idx:]
print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

# 再从训练集中划出验证集（最后 10% 的训练数据）
val_split = int(0.9 * len(X_train))
X_train_final, X_val = X_train[:val_split], X_train[val_split:]
y_train_final, y_val = y_train[:val_split], y_train[val_split:]
print(f"最终训练: {X_train_final.shape}, 验证: {X_val.shape}")

# ======================= 6. 归一化（基于最终训练集）=======================
scaler_X = StandardScaler()
X_train_flat = X_train_final.reshape(-1, X_train_final.shape[-1])
scaler_X.fit(X_train_flat)
X_train_norm = scaler_X.transform(X_train_flat).reshape(X_train_final.shape)
X_val_norm = scaler_X.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
X_test_norm = scaler_X.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

scaler_y = StandardScaler()
y_train_norm = scaler_y.fit_transform(y_train_final)
y_val_norm = scaler_y.transform(y_val)
y_test_norm = scaler_y.transform(y_test)

# ======================= 7. 构建并训练模型 =======================
model = build_tcn(input_shape=(TIMESTEPS, X.shape[-1]),
                  timesteps=TIMESTEPS,
                  filters=N_FILTERS,
                  kernel_size=KERNEL_SIZE,
                  dilations=DILATIONS,
                  dropout_rate=DROPOUT_RATE)
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
              loss='mse', metrics=['mae'])

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-6)
]

history = model.fit(X_train_norm, y_train_norm,
                    batch_size=BATCH_SIZE,
                    epochs=EPOCHS,
                    validation_data=(X_val_norm, y_val_norm),
                    callbacks=callbacks,
                    verbose=1)

# ======================= 8. 测试评估 =======================
y_pred_norm = model.predict(X_test_norm)
y_pred = scaler_y.inverse_transform(y_pred_norm)
y_test_phys = scaler_y.inverse_transform(y_test_norm)

rmse_x = np.sqrt(mean_squared_error(y_test_phys[:, 0], y_pred[:, 0]))
rmse_y = np.sqrt(mean_squared_error(y_test_phys[:, 1], y_pred[:, 1]))
corr_x = pearsonr(y_test_phys[:, 0], y_pred[:, 0])[0]
corr_y = pearsonr(y_test_phys[:, 1], y_pred[:, 1])[0]

print("\n===== 测试集结果 =====")
print(f"RMSE - vx: {rmse_x:.2f} mm/s, vy: {rmse_y:.2f} mm/s")
print(f"Correlation - vx: {corr_x:.4f}, vy: {corr_y:.4f}")
print(f"平均 RMSE: {(rmse_x+rmse_y)/2:.2f} mm/s")
print(f"平均 Correlation: {(corr_x+corr_y)/2:.4f}")

# ======================= 9. 绘图 =======================
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(y_test_phys[:200,0], label='True vx')
plt.plot(y_pred[:200,0], label='Pred vx')
plt.legend()
plt.title('vx')
plt.subplot(1,2,2)
plt.plot(y_test_phys[:200,1], label='True vy')
plt.plot(y_pred[:200,1], label='Pred vy')
plt.legend()
plt.title('vy')
plt.tight_layout()
plt.savefig('tcn_prediction.png')
plt.show()