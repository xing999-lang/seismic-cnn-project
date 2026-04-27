import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 1. 生成更复杂的数据（16x16 + 随机断层 + 强噪声）
def generate_data(n=2000):
    images = []
    labels = []

    for i in range(n):
        img = np.random.rand(16, 16) * 0.6  # 更强噪声

        if i < n // 2:
            # 多种随机断层（更复杂）
            row = np.random.randint(3, 13)

            for j in range(16):
                shift = np.random.randint(-1, 2)  # 随机偏移
                r = min(max(row + shift, 0), 15)
                img[r, j] += np.random.uniform(0.3, 0.8)

            labels.append(1)
        else:
            labels.append(0)

        images.append(img)

    return np.array(images).reshape(-1, 1, 16, 16), np.array(labels)

# 2. 生成数据
x, y = generate_data(2000)

# 3. 划分训练/测试集
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 4. 更强CNN + Dropout（防止过拟合）
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3),
    nn.ReLU(),
    nn.Conv2d(8, 16, kernel_size=3),
    nn.ReLU(),
    nn.Flatten(),
    nn.Dropout(0.5),   # 🔥关键：防止记忆
    nn.Linear(16 * 12 * 12, 1)
)

# 5. 损失函数 + 优化器
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 6. 训练（减少epoch避免记住）
epochs = 100
loss_list = []

for epoch in range(epochs):
    outputs = model(x_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_list.append(loss.item())

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 7. Loss曲线
plt.plot(loss_list)
plt.title("Loss Curve")
plt.show()

# 8. 测试集评估（关键！）
with torch.no_grad():
    preds = torch.sigmoid(model(x_test)) > 0.5
    acc = (preds == y_test).float().mean()

print("测试集准确率:", acc.item())