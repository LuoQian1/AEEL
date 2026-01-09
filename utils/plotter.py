import numpy as np
import matplotlib.pyplot as plt


def plot_results(result_file, layout='1x3'):
    if layout == '1x3':
        plot_results_1x3(result_file)
    elif layout == '2x2':
        plot_results_2x2(result_file)
    else:
        raise AssertionError(f'Unsupported layout `{layout}`')


def plot_results_1x3(result_file):
    fig, ax = plt.subplots(1, 3, figsize=(12, 6), tight_layout=True)
    ax = ax.ravel()
    metrics = ['Train Loss', 'Train Accuracy', 'Test Accuracy']
    with open(result_file, 'r') as f:
        lines = f.readlines()
    epoch_list = []
    train_loss_list = []
    train_acc_list = []
    test_acc_list = []
    best_epoch, best_acc = 0, 0.0
    for line in lines:
        if not line.startswith('epoch'):
            continue
        line = line.strip()
        epoch, train_loss, train_acc, test_acc = line.split(' | ')[:4]
        epoch_list.append(int(epoch.split(': ')[1]))
        train_loss_list.append(float(train_loss.split(': ')[1]))
        train_acc_list.append(float(train_acc.split(': ')[1]))
        test_acc_list.append(float(test_acc.split(': ')[1]))
        best_accuracy_epoch = line.split(' | ')[-1]
        best_acc = float(best_accuracy_epoch.split(' @ ')[0].split(': ')[1])
        best_epoch = int(best_accuracy_epoch.split(' @ ')[1].split(': ')[1])
    results = [
        np.array(train_loss_list),
        np.array(train_acc_list),
        np.array(test_acc_list)
    ]

    for i in range(len(metrics)):
        ax[i].plot(epoch_list, results[i], '-', label=metrics[i], linewidth=2)
        ax[i].set_title(metrics[i])
        ax[i].set_xlim(0, np.max(epoch_list))
        # ax[i].legend()
    ax[2].hlines(best_acc, 0, np.max(epoch_list), colors='red', linestyles='dashed')
    ax[2].plot(best_epoch, best_acc, 'ro')
    ax[2].annotate(f'({best_epoch}, {best_acc:.2f}%)', xy=(best_epoch, best_acc), xytext=(-30, -15), textcoords='offset points', color='red')

    result_dir = result_file.rsplit('/', 1)[0]
    fig.savefig(f'{result_dir}/results.png', dpi=300)
    plt.close(fig)


# def plot_results_2x2(result_file):
#     fig, ax = plt.subplots(2, 2, figsize=(12, 9), tight_layout=True)
#     ax = ax.ravel()
#     metrics = ['Train Loss', 'Train Accuracy', 'Test Loss', 'Test Accuracy']
#     with open(result_file, 'r') as f:
#         lines = f.readlines()
#     epoch_list = []
#     train_loss_list = []
#     train_acc_list = []
#     test_loss_list = []
#     test_acc_list = []
#     best_epoch, best_acc = 0, 0.0
#     for line in lines:
#         if not line.startswith('epoch'):
#             continue
#         line = line.strip()
#         epoch, train_loss, train_acc, test_loss, test_acc = line.split(' | ')[:5]
#         epoch_list.append(int(epoch.split(': ')[1]))
#         train_loss_list.append(float(train_loss.split(': ')[1]))
#         train_acc_list.append(float(train_acc.split(': ')[1]))
#         test_loss_list.append(float(test_loss.split(': ')[1]))
#         test_acc_list.append(float(test_acc.split(': ')[1]))
#         best_accuracy_epoch = line.split(' | ')[-1]
#         best_acc = float(best_accuracy_epoch.split(' @ ')[0].split(': ')[1])
#         best_epoch = int(best_accuracy_epoch.split(' @ ')[1].split(': ')[1])
#     results = [
#         np.array(train_loss_list),
#         np.array(train_acc_list),
#         np.array(test_loss_list),
#         np.array(test_acc_list)
#     ]
#
#     for i in range(len(metrics)):
#         ax[i].plot(epoch_list, results[i], '-', label=metrics[i], linewidth=2)
#         ax[i].set_title(metrics[i])
#         ax[i].set_xlim(0, np.max(epoch_list))
#         # ax[i].legend()
#     ax[-1].hlines(best_acc, 0, np.max(epoch_list), colors='red', linestyles='dashed')
#     ax[-1].plot(best_epoch, best_acc, 'ro')
#     ax[-1].annotate(f'({best_epoch}, {best_acc:.2f}%)', xy=(best_epoch, best_acc), xytext=(-30, -15), textcoords='offset points', color='red')
#
#     result_dir = result_file.rsplit('/', 1)[0]
#     fig.savefig(f'{result_dir}/results.png', dpi=300)
#     plt.close(fig)

def plot_results_2x2(result_file):
    import re
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 9), tight_layout=True)
    ax = ax.ravel()
    metrics = ['Train Loss', 'Train Accuracy', 'Test Loss', 'Test Accuracy']

    with open(result_file, 'r') as f:
        lines = f.readlines()

    epoch_list = []
    train_loss_list = []
    train_acc_list = []
    test_loss_list = []
    test_acc_list = []
    best_epoch = None
    best_acc = None

    for line in lines:
        if not line.startswith('epoch'):
            continue
        line = line.strip()
        # 按 ' | ' 分段并去空
        parts = [p.strip() for p in line.split(' | ') if p.strip() != '']
        info = {}
        for p in parts:
            if ': ' in p:
                k, v = p.split(': ', 1)
                info[k.strip()] = v.strip()
        # 安全读取每个字段（某些字段可能缺失）
        def safe_int_from_info(key, fallback=0):
            try:
                return int(info.get(key, fallback))
            except:
                # fallback: 从整行用正则抓
                m = re.search(rf'{re.escape(key)}:\s*(\d+)', line)
                return int(m.group(1)) if m else fallback

        def safe_float_from_info(key, fallback=0.0):
            val = info.get(key, None)
            if val is None:
                # 尝试用正则从行中抓第一个浮点数
                m = re.search(rf'{re.escape(key)}:\s*([-+]?\d*\.\d+|\d+)', line)
                return float(m.group(1)) if m else fallback
            # 取第一个数字
            m = re.search(r'([-+]?\d*\.\d+|\d+)', val)
            return float(m.group(1)) if m else fallback

        epoch_list.append(safe_int_from_info('epoch'))
        train_loss_list.append(safe_float_from_info('train loss'))
        train_acc_list.append(safe_float_from_info('train accuracy'))
        test_loss_list.append(safe_float_from_info('test loss'))
        test_acc_list.append(safe_float_from_info('test accuracy'))

        # best accuracy 可能存在于 info 中，或者不在（比如某些日志行）
        if 'best accuracy' in info:
            # 典型格式: '3.012 @ epoch: 001'
            best_str = info['best accuracy']
            # 先用更宽松的正则提取两个数字
            m = re.search(r'([-+]?\d*\.\d+|\d+)\s*@\s*epoch:\s*(\d+)', best_str)
            if m:
                best_acc = float(m.group(1))
                best_epoch = int(m.group(2))
            else:
                # 若没匹配到，就尝试整行匹配
                m2 = re.search(r'best accuracy:\s*([-+]?\d*\.\d+|\d+)\s*@\s*epoch:\s*(\d+)', line)
                if m2:
                    best_acc = float(m2.group(1))
                    best_epoch = int(m2.group(2))

    # 如果没读到任何 epoch（文件格式可能不同），直接返回
    if len(epoch_list) == 0:
        return

    results = [
        np.array(train_loss_list),
        np.array(train_acc_list),
        np.array(test_loss_list),
        np.array(test_acc_list)
    ]

    for i in range(len(metrics)):
        ax[i].plot(epoch_list, results[i], '-', label=metrics[i], linewidth=2)
        ax[i].set_title(metrics[i])
        ax[i].set_xlim(0, np.max(epoch_list))

    # 如果 best_acc/best_epoch 未被解析到，则取 test_accuracy 的最大点作为 best
    if best_acc is None or best_epoch is None:
        idx = int(np.argmax(results[3]))
        best_acc = float(results[3][idx])
        best_epoch = int(epoch_list[idx])

    ax[-1].hlines(best_acc, 0, np.max(epoch_list), linestyles='dashed')
    ax[-1].plot(best_epoch, best_acc, 'ro')
    ax[-1].annotate(f'({best_epoch}, {best_acc:.2f}%)', xy=(best_epoch, best_acc),
                    xytext=(-30, -15), textcoords='offset points', color='red')

    result_dir = result_file.rsplit('/', 1)[0]
    fig.savefig(f'{result_dir}/results.png', dpi=300)
    plt.close(fig)


def plot_results_cotraining(result_file):
    fig, ax = plt.subplots(2, 3, figsize=(14, 7), tight_layout=True)
    ax = ax.ravel()
    metrics = ['Net1 Train Loss', 'Net1 Train Accuracy', 'Net1 Test Accuracy',
               'Net2 Train Loss', 'Net2 Train Accuracy', 'Net2 Test Accuracy']
    with open(result_file, 'r') as f:
        lines = f.readlines()
    epoch_list = []
    train_loss_1_list = []
    train_loss_2_list = []
    train_acc_1_list = []
    train_acc_2_list = []
    test_acc_1_list = []
    test_acc_2_list = []
    best_epoch_1, best_acc_1 = 0, 0.0
    best_epoch_2, best_acc_2 = 0, 0.0
    for line in lines:
        if not line.startswith('epoch'):
            continue
        line = line.strip()
        epoch, train_loss, train_acc, test_acc = line.split(' | ')[:4]
        epoch_list.append(int(epoch.split(': ')[1]))
        train_loss1, train_loss2 = map(lambda x: float(x), train_loss.split(': ')[1].lstrip('(').rstrip(')').split('/'))
        train_acc1, train_acc2 = map(lambda x: float(x), train_acc.split(': ')[1].lstrip('(').rstrip(')').split('/'))
        test_acc1, test_acc2 = map(lambda x: float(x), test_acc.split(': ')[1].lstrip('(').rstrip(')').split('/'))
        train_loss_1_list.append(train_loss1)
        train_loss_2_list.append(train_loss2)
        train_acc_1_list.append(train_acc1)
        train_acc_2_list.append(train_acc2)
        test_acc_1_list.append(test_acc1)
        test_acc_2_list.append(test_acc2)

        best_accuracy_epoch = line.split(' | ')[-1]
        best_acc_1, best_acc_2 = map(lambda x: float(x), best_accuracy_epoch.split(' @ ')[0].split(': ')[1].lstrip('(').rstrip(')').split('/'))
        best_epoch_1, best_epoch_2 = map(lambda x: int(x), best_accuracy_epoch.split(' @ ')[1].split(': ')[1].lstrip('(').rstrip(')').split('/'))
    results = [
        np.array(train_loss_1_list),
        np.array(train_acc_1_list),
        np.array(test_acc_1_list),
        np.array(train_loss_2_list),
        np.array(train_acc_2_list),
        np.array(test_acc_2_list)
    ]

    for i in range(len(metrics)):
        ax[i].plot(epoch_list, results[i], '-', label=metrics[i], linewidth=2)
        ax[i].set_title(metrics[i])
        ax[i].set_xlim(0, np.max(epoch_list))
        # ax[i].legend()
    ax[2].hlines(best_acc_1, 0, best_epoch_1, colors='red', linestyles='dashed')
    ax[2].plot(best_epoch_1, best_acc_1, 'ro')
    ax[2].annotate(f'({best_epoch_1}, {best_acc_1:.2f}%)', xy=(best_epoch_1, best_acc_1), xytext=(-30, -15), textcoords='offset points', color='red')
    ax[5].hlines(best_acc_2, 0, best_epoch_2, colors='red', linestyles='dashed')
    ax[5].plot(best_epoch_2, best_acc_2, 'ro')
    ax[5].annotate(f'({best_epoch_2}, {best_acc_2:.2f}%)', xy=(best_epoch_2, best_acc_2), xytext=(-30, -15), textcoords='offset points', color='red')

    result_dir = result_file.rsplit('/', 1)[0]
    fig.savefig(f'{result_dir}/results.png', dpi=300)
    plt.close(fig)



if __name__ == '__main__':
    logfile_path = '../Results/20200622_113934-cifar100-clean_openset0.2_baseline-resnet18-bestAcc_81.0125/log.txt'
    plot_results(logfile_path)
    # plt.show()
