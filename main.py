#coding=utf-8
"""
 主程序：主要完成四个功能
（1）训练：定义网络，损失函数，优化器，进行训练，生成模型
（2）验证：验证模型准确率
（3）测试：测试模型在测试集上的准确率
（4）help：打印log信息
"""

import os
import torch as t
from data.dataset import DogCat
from torch.utils.data import DataLoader
from torchnet import meter
from utils.visualize import Visualizer
from torchvision import models
from torch import nn
import time
from config import opt

"""模型训练"""


def train(**kwargs):
	opt.parse(kwargs)
	vis = Visualizer(opt.env)

	# (1) 加载模型：使用预训练的 ResNet34
	model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
	model.fc = nn.Linear(512, 2)

	if opt.use_gpu:
		model.cuda()

	# (2) 处理数据
	train_data = DogCat(opt.train_data_root, train=True)
	val_data = DogCat(opt.train_data_root, train=False)

	train_dataloader = DataLoader(train_data, opt.batch_size, shuffle=True, num_workers=opt.num_workers)
	val_dataloader = DataLoader(val_data, opt.batch_size, shuffle=False, num_workers=opt.num_workers)

	# (3) 定义损失函数和优化器
	criterion = t.nn.CrossEntropyLoss()
	lr = opt.lr
	optimizer = t.optim.SGD(model.parameters(), lr=opt.lr, weight_decay=opt.weight_decay)

	# (4) 统计指标
	loss_meter = meter.AverageValueMeter()
	confusion_matrix = meter.ConfusionMeter(2)
	previous_loss = 1e10

	# (5) 开始训练
	for epoch in range(opt.max_epoch):
		loss_meter.reset()
		confusion_matrix.reset()

		for ii, (data, label) in enumerate(train_dataloader):
			# 统一使用 imgs 和 labels，避免冲突
			imgs = data
			labels = label

			if opt.use_gpu:
				imgs, labels = imgs.cuda(), labels.cuda()

			optimizer.zero_grad()
			score = model(imgs)  # 👈 这里已修正：从 input 改为 imgs
			loss = criterion(score, labels)
			loss.backward()
			optimizer.step()

			# 更新指标
			loss_meter.add(loss.item())
			confusion_matrix.add(score.detach(), labels.detach())

			if ii % opt.print_freq == opt.print_freq - 1:
				vis.plot('loss', loss_meter.value()[0])
				print(f"ii: {ii}, loss: {loss_meter.value()[0]}")

		# 保存模型
		if not os.path.exists('checkpoints'):
			os.mkdir('checkpoints')
		name = time.strftime('model_%m%d_%H_%M_%S.pth')
		t.save(model.state_dict(), os.path.join('checkpoints', name))

		# 验证集评估
		val_cm, val_accuracy = val(model, val_dataloader)
		vis.plot('val_accuracy', val_accuracy)
		print(f"epoch: {epoch}, loss: {loss_meter.value()[0]}, accuracy: {val_accuracy}%")

		if loss_meter.value()[0] > previous_loss:
			lr = lr * opt.lr_decay
			for param_group in optimizer.param_groups:
				param_group["lr"] = lr
		previous_loss = loss_meter.value()[0]


@t.no_grad()
def val(model, dataloader):
	model.eval()
	confusion_matrix = meter.ConfusionMeter(2)
	for ii, (data, label) in enumerate(dataloader):
		imgs, labels = data, label  # 👈 这里也已修正
		if opt.use_gpu:
			imgs, labels = imgs.cuda(), labels.cuda()
		score = model(imgs)
		confusion_matrix.add(score.detach(), labels.detach())

	model.train()
	cm_value = confusion_matrix.value()
	accuracy = 100. * (cm_value[0][0] + cm_value[1][1]) / (cm_value.sum())
	return confusion_matrix, accuracy


def test(**kwargs):
	"""测试模型在测试集上的表现并生成结果"""
	opt.parse(kwargs)

	# 1. 加载数据
	test_data = DogCat(opt.test_data_root, test=True)
	test_dataloader = DataLoader(test_data, batch_size=opt.batch_size, shuffle=False, num_workers=opt.num_workers)
	results = []

	# 2. 加载模型
	model = models.resnet34(weights=None)
	model.fc = nn.Linear(512, 2)

	if opt.load_model_path:
		model.load_state_dict(t.load(opt.load_model_path))
	else:
		print("错误：请指定模型路径！")
		return

	if opt.use_gpu:
		model.cuda()
	model.eval()

	# 3. 开始测试
	print("开始生成预测结果...")
	with t.no_grad():
		for ii, (data, ids) in enumerate(test_dataloader):
			imgs = data
			if opt.use_gpu:
				imgs = imgs.cuda()
			score = model(imgs)

			# 提取预测结果：1代表dog, 0代表cat
			_, predicted = t.max(score.data, 1)
			predicted = predicted.cpu().numpy().tolist()

			# 直接将 IDs Tensor 转为列表
			img_ids = ids.numpy().tolist()

			for img_id, label in zip(img_ids, predicted):
				results.append([img_id, label])

	# 4. 排序并写入 CSV
	results = sorted(results, key=lambda x: x[0])
	write_csv(results, opt.result_file)
	print(f"测试完成！共处理 {len(results)} 张图片。结果已保存至: {opt.result_file}")


def write_csv(results, file_name):
	import csv
	with open(file_name, 'w', newline='') as f:
		writer = csv.writer(f)
		writer.writerow(['id', 'label'])
		writer.writerows(results)

import fire

if __name__ == '__main__':
	fire.Fire()