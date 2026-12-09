"""第一题 SDPA 通用自测：测试与实现分离，必需依赖只有 NumPy。

仅测基线：python evaluate_baseline.py --implementation baseline.py
仅测优化：python evaluate_baseline.py --implementation youhua.py
成对比较：python evaluate_baseline.py --implementation youhua.py --baseline baseline.py
各实现文件应提供 sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None)。

默认预热 5 次、测量 20 次。成对模式使用同一份新输入，交替执行，奇数测量
次数自动补成偶数。原始记录、中位数、最小/最大耗时、逐次误差及文件哈希存入 JSON。
--check-only 仅检查正确性；--quick 缩减性能规模，不代表完整性能覆盖。
内存默认在计时结束后另测：每个实现/用例/重复均启动新进程，单次冷调用，
读取操作系统高水位。它是进程内存，不是临时数组精确字节数。--skip-memory
可跳过内存；--memory-repeat 默认 3。准备阶段的高水位也会单独记录。
这里提供独立、公开的代表性用例，不声称包含未分发的官方或隐藏用例。
"""

import argparse
import ast
import contextlib
import gc
import hashlib
import html
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import tempfile
import tokenize
import shutil
import traceback
import unicodedata
from datetime import datetime

# NumPy 在 main 中、设置线程环境变量之后导入。
np = None




def reference_sdpa(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """独立 float64 参考：逐批次/头用 einsum 计算，不调用待测实现。

    掩码和全屏蔽行分别处理；参考结果不转回 float32。
    """
    bsz, heads, lq, width = q.shape
    lk, dv = v.shape[-2:]
    factor = 1 / np.sqrt(width) if scale is None else float(scale)
    result = np.zeros((bsz, heads, lq, dv), dtype=np.float64)
    fully_masked = np.zeros((bsz, heads, lq), dtype=bool)
    mask = None if attn_mask is None else np.broadcast_to(
        attn_mask, (bsz, heads, lq, lk))
    for b in range(bsz):
        for h in range(heads):
            scores = np.einsum('id,jd->ij', q[b, h].astype(np.float64),
                               k[b, h].astype(np.float64), optimize=False)
            scores *= factor
            if mask is not None:
                if mask.dtype == np.bool_:
                    scores[~mask[b, h]] = -np.inf
                else:
                    scores += mask[b, h].astype(np.float64)
            if is_causal:
                for i in range(lq):
                    scores[i, i + 1:] = -np.inf
            valid = np.any(np.isfinite(scores), axis=1)
            fully_masked[b, h] = ~valid
            if valid.any():
                rows = scores[valid]
                rows = np.exp(rows - rows.max(axis=1)[:, None])
                rows /= rows.sum(axis=1)[:, None]
                result[b, h, valid] = np.einsum(
                    'ij,jd->id', rows, v[b, h].astype(np.float64), optimize=False)
    return result, fully_masked


def make_inputs(spec, seed):
    """固定形状/设置，使用记录的种子生成输入；不计入算子耗时。"""
    rng = np.random.default_rng(seed)
    b, h, lq, lk, d, dv = spec['shape']
    magnitude = 10 if spec.get('extreme') else 1
    def array(shape):
        if spec.get('noncontiguous'):
            big = rng.uniform(-magnitude, magnitude,
                              size=(*shape[:-1], shape[-1] * 2)).astype(np.float32)
            return big[..., ::2]
        return rng.uniform(-magnitude, magnitude, size=shape).astype(np.float32)
    q, k, v = array((b, h, lq, d)), array((b, h, lk, d)), array((b, h, lk, dv))
    if spec.get('near_tie'):
        q.fill(10)
        k.fill(10)
        k[..., ::2, 0] = np.nextafter(np.float32(10), np.float32(0))
        v.fill(10)
        v[..., ::2, :] = -10
    if spec.get('negative_strides'):
        q, k, v = q[..., ::-1], k[..., ::-1], v[..., ::-1]
    kind = spec.get('mask', 'none')
    mask = None
    if kind == 'bool':
        mask = rng.random((lq, lk)) > .3
    elif kind == 'broadcast_bool':
        mask = rng.random((b, 1, 1, lk)) > .3
    elif kind == 'bool_vector':
        mask = rng.random(lk) > .3
        mask[0] = False
    elif kind == 'bool_scalar':
        mask = np.array(spec.get('mask_value', True), dtype=bool)
    elif kind == 'bool_full':
        mask = rng.random((b, h, lq, lk)) > .3
        mask[..., 0, :] = False
    elif kind == 'all_masked':
        mask = np.zeros((lq, lk), dtype=bool)
    elif kind == 'mixed_bool':
        mask = rng.random((lq, lk)) > .3
        mask[0] = False
    elif kind in ('add32', 'add64', 'large_add', 'mixed_add'):
        dtype = np.float32 if kind == 'add32' else np.float64
        mask = rng.uniform(-2, 2, size=(1, h, lq, lk)).astype(dtype)
        if kind == 'large_add':
            mask = 10000 - rng.uniform(0, 1e-6, size=(1, h, lq, lk))
            mask[..., 0] = -10000
        else:
            mask[..., ::3] = -np.inf
        if kind == 'mixed_add':
            mask[..., 0, :] = -np.inf
    elif kind == 'noncontiguous_mask':
        mask = (rng.random((lq, lk * 2)) > .3)[:, ::2]
    elif kind in ('add_vector', 'add_scalar', 'add_broadcast', 'add_2d'):
        if kind == 'add_scalar':
            mask = np.array(spec.get('mask_value', -10000.0), dtype=np.float64)
        else:
            shape = {'add_vector': (lk,), 'add_broadcast': (b, 1, lq, lk),
                     'add_2d': (lq, lk)}[kind]
            mask = rng.uniform(-10000, 10000, size=shape).astype(np.float64)
            mask[..., 0] = -np.inf
    elif kind != 'none':
        raise ValueError(f'未知掩码类型：{kind}')
    if spec.get('near_tie_mask'):
        q.fill(0)
        k.fill(0)
        v.fill(10)
        v[..., ::2, :] = -10
        mask = np.full((1, h, lq, lk), 10000.0, dtype=np.float64)
        mask[..., ::2] = 10000.0 - 1e-4
    kwargs = dict(attn_mask=mask, is_causal=spec.get('causal', False),
                  scale=spec.get('scale'))
    return q, k, v, kwargs


def snapshots(q, k, v, kwargs):
    """保存比特和布局；可发现数值相同但符号位、形状或写权限被修改。"""
    arrays = [q, k, v]
    if kwargs['attn_mask'] is not None:
        arrays.append(kwargs['attn_mask'])
    return [(a, a.shape, a.strides, a.dtype.str, a.flags.writeable, a.tobytes())
            for a in arrays]


class ValidationError(AssertionError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


def check_inputs(saved):
    for index, (a, shape, strides, dtype, writeable, contents) in enumerate(saved):
        if (a.shape != shape or a.strides != strides or a.dtype.str != dtype or
                a.flags.writeable != writeable or a.tobytes() != contents):
            raise ValidationError('算子修改了输入或掩码', {'input_index': index})


def finite_number(value):
    value = float(value)
    return value if np.isfinite(value) else str(value)


def check_output(actual, expected, fully_masked, saved):
    """容差逐元素检查；还检查形状、类型、有限性、全屏蔽行与输入未修改。"""
    if not isinstance(actual, np.ndarray):
        raise ValidationError('输出不是 NumPy 数组')
    if actual.shape != expected.shape or actual.dtype != np.float32:
        raise ValidationError(f'输出形状或类型错误：{actual.shape}, {actual.dtype}',
                              {'expected_shape': list(expected.shape),
                               'actual_shape': list(actual.shape), 'dtype': str(actual.dtype)})
    check_inputs(saved)
    if not np.isfinite(actual).all():
        index = tuple(int(i) for i in np.argwhere(~np.isfinite(actual))[0])
        raise ValidationError('输出包含 NaN 或无穷',
                              {'index': index, 'actual': finite_number(actual[index])})
    if np.any(actual[fully_masked] != 0):
        raise ValidationError('完全被屏蔽的行没有严格输出零')
    error = np.abs(actual.astype(np.float64) - expected)
    tolerance = 1e-4 + 1e-3 * np.abs(expected)
    ratio = float(np.max(error / tolerance))
    if ratio > 1:
        index = tuple(int(i) for i in np.unravel_index(np.argmax(error / tolerance), error.shape))
        raise ValidationError(f'超过逐元素误差容限，最大误差/容差 = {ratio:.6g}',
                              {'index': index, 'actual': finite_number(actual[index]),
                               'reference': finite_number(expected[index]),
                               'abs_error': float(error[index]), 'tolerance': float(tolerance[index])})
    return {'max_abs_error': float(error.max()), 'max_error_to_tolerance': ratio,
            'fully_masked_rows': int(fully_masked.sum())}


def correctness_cases():
    base = (2, 4, 7, 11, 32, 64)
    cases = []
    for kind in ('none', 'bool', 'broadcast_bool', 'all_masked', 'mixed_bool',
                 'add32', 'add64', 'mixed_add', 'large_add', 'noncontiguous_mask'):
        cases.append(dict(name=kind, shape=base, mask=kind))
    cases.extend([
        dict(name='causal_lq_lt_lk', shape=base, causal=True),
        dict(name='causal_lq_gt_lk', shape=(1, 1, 11, 7, 64, 32), causal=True),
        dict(name='causal_and_bool', shape=base, mask='mixed_bool', causal=True),
        dict(name='causal_and_add', shape=base, mask='mixed_add', causal=True),
        dict(name='noncontiguous_qkv', shape=base, noncontiguous=True),
        dict(name='scale_zero', shape=base, scale=0),
        dict(name='scale_negative_limit', shape=base, scale=-10, extreme=True),
        dict(name='scale_positive_limit', shape=base, scale=10, extreme=True),
        dict(name='near_tied_large_scores', shape=base, near_tie=True),
        dict(name='near_tied_scores_scale10', shape=(1, 1, 4, 16, 64, 32),
             near_tie=True, scale=10),
        dict(name='large_mask_tiny_differences', shape=(1, 1, 4, 16, 32, 64),
             near_tie_mask=True),
        dict(name='minimal_shape', shape=(1, 1, 1, 1, 1, 1)),
        dict(name='leading_masked_keys', shape=base, mask='bool_vector'),
        dict(name='bool_scalar_true', shape=base, mask='bool_scalar'),
        dict(name='bool_scalar_false', shape=base, mask='bool_scalar', mask_value=False),
        dict(name='bool_full_per_head', shape=base, mask='bool_full'),
        dict(name='additive_vector', shape=base, mask='add_vector'),
        dict(name='additive_scalar', shape=base, mask='add_scalar'),
        dict(name='additive_scalar_all_masked', shape=base, mask='add_scalar', mask_value=-np.inf),
        dict(name='additive_batch_broadcast', shape=base, mask='add_broadcast'),
        dict(name='additive_2d', shape=base, mask='add_2d'),
        dict(name='negative_input_strides', shape=base, negative_strides=True),
        dict(name='beyond_128_boundary', shape=(1, 1, 129, 257, 32, 64),
             mask='mixed_add', causal=True),
        dict(name='zero_scale_with_masks', shape=base, mask='mixed_bool', scale=0),
    ])
    # 16 个 B/H/D/Dv 组合；避免只在单一形状上检查掩码。
    for b in (1, 2):
        for h in (1, 4):
            for d in (32, 64):
                for dv in (32, 64):
                    cases.append(dict(name=f'dimensions_{b}_{h}_{d}_{dv}',
                                      shape=(b, h, 9, 13, d, dv), causal=True,
                                      mask='mixed_bool' if d != dv else 'none'))
    return cases


def performance_cases(quick):
    """代表性组合，不展开完整笛卡尔积；quick 保留主要维度覆盖。"""
    lengths = (64, 256) if quick else (64, 256, 512, 1024)
    cases = [dict(name=f'causal_{n}', shape=(1, 4, n, n, 64, 64), causal=True)
             for n in lengths]
    cases.extend([
        dict(name='unmasked_256', shape=(1, 4, 256, 256, 64, 64)),
        dict(name='rectangular_bool', shape=(1, 4, 128, 256, 32, 64), mask='bool'),
        # 短序列：比较 Dv > Lk 和 Dv == Lk 的归一化开销。
        dict(name='short_dv_gt_lk', label='短序列', shape=(1, 1, 16, 16, 32, 64)),
        dict(name='short_dv_eq_lk', shape=(1, 1, 32, 32, 64, 32), causal=True),
        # 补齐多批次、单头和 Dv=32 的中等规模组合。
        dict(name='batch2_head1_dv32', shape=(2, 1, 256, 256, 32, 32)),
        dict(name='batch2_head4_dv32', shape=(2, 4, 128, 256, 64, 32), causal=True),
        dict(name='rectangular_add32', shape=(1, 1, 256, 128, 64, 32), mask='add32'),
        dict(name='rectangular_causal_reverse', shape=(1, 4, 256, 128, 32, 64), causal=True),
        dict(name='broadcast_bool_batch2', label='广播',
             shape=(2, 4, 64, 128, 32, 64), mask='broadcast_bool'),
        dict(name='noncontiguous_medium', label='非连续',
             shape=(1, 4, 128, 256, 64, 32), noncontiguous=True, mask='noncontiguous_mask'),
    ])
    if not quick:
        cases.extend([
            dict(name='batch2_head1_512_dv32', shape=(2, 1, 512, 512, 32, 32), causal=True),
            dict(name='batch2_head4_512_dv32', shape=(2, 4, 512, 512, 64, 32)),
            dict(name='head1_1024_dv32', shape=(1, 1, 1024, 1024, 32, 32), causal=True),
            dict(name='rectangular_add64_long', shape=(2, 1, 256, 1024, 64, 32), mask='add64'),
            dict(name='rectangular_causal_long_queries',
                 shape=(1, 4, 1024, 256, 32, 64), causal=True),
            dict(name='causal_additive_masked_rows', label='因果+加性',
                 shape=(2, 4, 256, 512, 32, 64), mask='mixed_add', causal=True),
        ])
    return cases


def capture_info(func):
    stream = io.StringIO()
    # 环境探测的提示也存入报告，避免打断终端表格。
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        func()
    return stream.getvalue()


def display_width(text):
    """按终端显示宽度计算，保证中文表头与数字对齐。"""
    return sum(0 if unicodedata.combining(c) else
               2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in str(text))


def fit_cell(value, width, right=False):
    text = str(value)
    if display_width(text) > width:
        shortened = ''
        for character in text:
            if display_width(shortened + character) > width - 3:
                break
            shortened += character
        text = shortened + '...'
    padding = ' ' * max(0, width - display_width(text))
    return padding + text if right else text + padding


class TerminalUI:
    """无需额外依赖的终端摘要；重定向输出时自动关闭动态进度。"""

    def __init__(self, paired, progress=True):
        self.paired = paired
        self.live = progress and sys.stdout.isatty()
        self.line_width = min(78, max(40, shutil.get_terminal_size((80, 24)).columns - 2))
        self.progress_width = 0
        self.widths = [11, 21, 10, 10, 7] if paired else [12, 23, 16]

    def clear_progress(self):
        if self.progress_width:
            print('\r' + ' ' * self.progress_width + '\r', end='', flush=True)
            self.progress_width = 0

    def line(self, text=''):
        self.clear_progress()
        print(text, flush=True)

    def section(self, title):
        self.line()
        self.line(title)
        self.line('-' * self.line_width)

    def progress(self, title, done, total):
        if not self.live:
            return
        filled = int(16 * done / total)
        text = f'{title}  [{"#" * filled}{"-" * (16 - filled)}] {done}/{total}'
        text = fit_cell(text, self.line_width).rstrip()
        width = display_width(text)
        print('\r' + text + ' ' * max(0, self.progress_width - width), end='', flush=True)
        self.progress_width = width

    def header(self, args, environment):
        self.section('SDPA 评测  |  ' + ('基线与优化版本成对比较' if self.paired else '单文件测试'))
        self.line(f'  待测文件  {args.implementation.name} :: {args.function}')
        if self.paired:
            self.line(f'  对照基线  {args.baseline.name} :: {args.baseline_function}')
        self.line(f'  测试设置  {args.threads} 线程 / 预热 {args.warmup} 次 / 测量 {args.repeat} 次'
                  f' / {"快速" if args.quick else "完整"}模式')
        if args.requested_repeat != args.repeat:
            self.line(f'  顺序均衡  请求 {args.requested_repeat} 次，补至 {args.repeat} 次，两种顺序各一半')
        if args.check_only:
            self.line('  运行方式  仅检查正确性，不进行计时')
        elif args.memory_only:
            self.line('  运行方式  仅测独立进程内存，不进行计时')
        self.line(f'  软件环境  Python {platform.python_version()} / NumPy {np.__version__}')
        blas = environment.get('blas', {})
        blas_label = ' '.join(x for x in (blas.get('name'), blas.get('version')) if x)
        if blas_label:
            self.line('  BLAS      ' + fit_cell(blas_label, self.line_width - 12).rstrip())
        cpus = environment.get('windows_device', {}).get('cpu', [])
        cpu = environment.get('cpu_model') or (cpus[0].get('Name', '') if cpus else environment.get('processor', ''))
        if cpu:
            self.line('  CPU       ' + fit_cell(cpu.strip(), self.line_width - 12).rstrip())
        phys = environment.get('physical_cores')
        logi = environment.get('logical_cpus')
        ram = environment.get('ram_bytes')
        hw_parts = []
        if phys or logi:
            hw_parts.append(f'{phys if phys else "?"} 物理核 / {logi if logi else "?"} 逻辑核')
        if ram:
            hw_parts.append(f'{ram / (1024 ** 3):.1f} GiB RAM')
        if hw_parts:
            self.line('  硬件规格  ' + '  |  '.join(hw_parts))

    def table_border(self):
        self.line('+' + '+'.join('-' * (width + 2) for width in self.widths) + '+')

    def row(self, cells, header=False, right_from=2):
        self.line('| ' + ' | '.join(fit_cell(value, width, right=(not header and i >= right_from))
                                    for i, (value, width) in enumerate(zip(cells, self.widths))) + ' |')

    def performance_header(self):
        self.section('2. 性能结果  |  耗时为中位数，单位 ms')
        self.table_border()
        self.row(['用例', 'B,H,Lq,Lk,D,Dv', '基线ms', '待测ms', '加速比'] if self.paired else
                 ['用例', 'B,H,Lq,Lk,D,Dv', '待测 ms'], header=True)
        self.table_border()

    def performance_row(self, entry, index=None):
        spec = entry['case']
        mask = spec.get('mask', 'none')
        name = spec.get('label') or ('因果' if spec.get('causal') else
                                    '布尔' if mask in ('bool', 'broadcast_bool') else
                                    '加性' if mask.startswith('add') else '无掩码')
        if index is not None:
            name = f'{index:02d} {name}'
        shape = ','.join(str(n) for n in spec['shape'])
        target = entry['results']['target']['median_ms']
        if self.paired:
            baseline = entry['results']['baseline']['median_ms']
            self.row([name, shape, f'{baseline:.4f}', f'{target:.4f}',
                      f"{entry['speedup']:.3f}x"])
        else:
            self.row([name, shape, f'{target:.4f}'])

    def timing_ranges(self, entries):
        """直接显示本轮原始测量的最小/最大值，不添加自行定义的判定阈值。"""
        if not entries:
            return
        self.section('本轮耗时范围  |  单位 ms，编号对应上表')
        previous_widths = self.widths
        try:
            self.widths = [4, 13, 13, 13, 13] if self.paired else [4, 17, 17]
            self.table_border()
            self.row(['编号', '基线最小', '基线最大', '待测最小', '待测最大'] if self.paired else
                     ['编号', '待测最小', '待测最大'], header=True)
            self.table_border()
            for index, entry in enumerate(entries, 1):
                target = entry['results']['target']
                if self.paired:
                    baseline = entry['results']['baseline']
                    cells = [f'{index:02d}', f"{baseline['min_ms']:.4f}",
                             f"{baseline['max_ms']:.4f}", f"{target['min_ms']:.4f}",
                             f"{target['max_ms']:.4f}"]
                else:
                    cells = [f'{index:02d}', f"{target['min_ms']:.4f}", f"{target['max_ms']:.4f}"]
                self.row(cells, right_from=1)
            self.table_border()
            self.line('  范围直接取自本轮测量；逐次原始耗时完整保存在 JSON。')
        finally:
            self.widths = previous_widths

    def memory_results(self, entries):
        previous_widths = self.widths
        try:
            for metric, title in (
                    ('resident', '进程工作集/RSS 高水位'),
                    ('private_commit', '进程私有提交量高水位（Windows）')):
                first = entries[0]['results']['target']['summary']
                if first[metric + '_highwater_until_return'] is None:
                    continue
                self.section(title + '  |  MiB，显示独立进程测量的中位数')
                self.widths = [4, 11, 11, 11, 11, 10] if self.paired else [4, 15, 15, 12]
                self.table_border()
                self.row(['编号', '基准备峰', '基结束峰', '测准备峰', '测结束峰', '新峰基/测']
                         if self.paired else ['编号', '准备阶段峰值', '调用结束峰值', '新增峰次数'], header=True)
                self.table_border()
                for index, entry in enumerate(entries, 1):
                    def cells_for(label):
                        summary = entry['results'][label]['summary']
                        pre = summary['pre_call_' + metric + '_highwater']['median_bytes'] / (1024 ** 2)
                        post = summary[metric + '_highwater_until_return']['median_bytes'] / (1024 ** 2)
                        count = summary['new_' + metric + '_highwater_count']
                        return f'{pre:.2f}', f'{post:.2f}', f"{count}/{summary['repetitions']}"
                    target_pre, target_post, target_count = cells_for('target')
                    if self.paired:
                        base_pre, base_post, base_count = cells_for('baseline')
                        cells = [f'{index:02d}', base_pre, base_post, target_pre,
                                 target_post, base_count + '|' + target_count]
                    else:
                        cells = [f'{index:02d}', target_pre, target_post, target_count]
                    self.row(cells, right_from=1)
                self.table_border()
            self.line('  准备峰：导入及输入准备后的累计高水位；结束峰：调用返回后立即读取的累计高水位。')
            self.line('  新增峰次数为 0 只说明未超过准备期高水位，不能单独确定本次调用峰值，更不表示零开销。')
            self.line('  这是进程级内存，包含解释器、库、输入、输出及工作区；不作“结束峰-起始值”的临时数组推断。')
            self.line('  私有提交量是已提交的私有虚拟内存，不是实际交换文件占用，也不等于工作集。')
        finally:
            self.widths = previous_widths

    def finish(self, report, output, html_output=None):
        self.section('评测结果  |  ' + ('全部通过' if report['status'] == 'passed' else '未通过'))
        passed = sum(case['passed'] for case in report['correctness'])
        self.line(f'  正确性    {passed}/{len(correctness_cases())} 组通过')
        summary = report.get('summary') or {}
        if summary.get('target_max_error_to_tolerance') is not None:
            self.line(f"  数值误差  最大绝对误差 {summary['target_max_abs_error']:.3e}"
                      f" / 最大误差容差比 {summary['target_max_error_to_tolerance']:.4f} (<= 1.0)")
        if report['status'] != 'passed':
            active = report.get('active_check', {})
            if active:
                self.line(f"  失败位置  {active.get('case', '?')} / {active.get('implementation', '?')}")
            error = report['error']
            self.line(f"  错误类型  {error['type']}")
            self.line(f"  错误详情  {error['message']}")
            for failure in report.get('correctness_failures', [])[:4]:
                self.line(f"  失败用例  {failure['case']} / {failure['implementation']}：{failure['message']}")
            self.line('  本轮未完成或未通过，不提供有效加速结论；已保存现有记录。')
        else:
            if report['settings']['check_only']:
                self.line('  性能测量  已按 --check-only 跳过')
            elif report['settings']['memory_only']:
                self.line('  时间测量  已按 --memory-only 跳过')
            else:
                self.line(f"  性能用例  {len(report['performance'])} 组完成，每次输出均已检查")
            if report.get('memory'):
                self.line(f"  内存测量  {len(report['memory'])} 组完成，独立进程的原始计数器和核验结果已保存")
            if self.paired and report['performance']:
                self.line('  加速比    基线中位耗时 / 待测中位耗时；大于 1 表示更快')
                if summary.get('geomean_speedup') is not None:
                    self.line(f"  加速汇总  几何平均 {summary['geomean_speedup']:.3f}x"
                              f" | 最小 {summary['min_speedup']:.3f}x ({summary['min_speedup_case']})"
                              f" | 最大 {summary['max_speedup']:.3f}x ({summary['max_speedup_case']})")
                if report.get('same_source_control'):
                    self.line('  对照自检  两端源代码结构相同；比例用于观察计时偏差，不表示代码优化')
        for note in report.get('notes', []):
            self.line('  提示      ' + note)
        self.line('  完整数据  原始耗时、误差、设备环境及代码哈希均在 JSON 中')
        self.line()
        self.line('  JSON 报告：')
        self.line(f'  {output.resolve()}')
        if html_output is not None:
            self.line('  可视化报告：')
            self.line(f'  {html_output.resolve()}')
        self.line()


def parse_blas_summary(numpy_config):
    """从 np.show_config() 文本中提取 BLAS 名称与版本，便于报告展示。"""
    if not numpy_config:
        return {}
    lines = numpy_config.splitlines()
    in_blas = False
    blas_indent = None
    info = {}
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if stripped.startswith('blas:'):
            in_blas = True
            blas_indent = indent
            continue
        if in_blas:
            if indent <= blas_indent:
                break
            for key in ('name', 'version', 'implementation', 'lib directory'):
                prefix = key + ':'
                if stripped.startswith(prefix):
                    info[key.replace(' ', '_')] = stripped[len(prefix):].strip().strip('"\', ')
    if not info:
        match = re.search(r'(openblas|mkl|blis|accelerate|atlas)[^\n",]*', numpy_config, re.IGNORECASE)
        if match:
            info['name'] = match.group(0).strip().strip('"\', ')
    return info


def windows_native_hardware_info():
    """不依赖 WMI/CIM 的 Windows 硬件信息读取，避免受限环境下缺失 CPU/RAM/物理核。"""
    hw = {}
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            name, _ = winreg.QueryValueEx(key, 'ProcessorNameString')
            if isinstance(name, str) and name.strip():
                hw['cpu_model'] = name.strip()
    except OSError:
        pass
    try:
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ('dwLength', wintypes.DWORD),
                ('dwMemoryLoad', wintypes.DWORD),
                ('ullTotalPhys', ctypes.c_uint64),
                ('ullAvailPhys', ctypes.c_uint64),
                ('ullTotalPageFile', ctypes.c_uint64),
                ('ullAvailPageFile', ctypes.c_uint64),
                ('ullTotalVirtual', ctypes.c_uint64),
                ('ullAvailVirtual', ctypes.c_uint64),
                ('ullAvailExtendedVirtual', ctypes.c_uint64),
            ]
        mem = MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(MemoryStatusEx)
        kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MemoryStatusEx)]
        kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
        if kernel.GlobalMemoryStatusEx(ctypes.byref(mem)):
            hw['ram_bytes'] = int(mem.ullTotalPhys)

        # RelationProcessorCore = 0: 统计物理核心数
        kernel.GetLogicalProcessorInformationEx.argtypes = [
            wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetLogicalProcessorInformationEx.restype = wintypes.BOOL
        buf_len = wintypes.DWORD(0)
        kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
        if buf_len.value > 0:
            buf = (ctypes.c_byte * buf_len.value)()
            if kernel.GetLogicalProcessorInformationEx(0, ctypes.byref(buf), ctypes.byref(buf_len)):
                raw = bytes(buf)
                offset = 0
                cores = 0
                while offset + 8 <= buf_len.value:
                    rel = int.from_bytes(raw[offset:offset + 4], 'little')
                    size = int.from_bytes(raw[offset + 4:offset + 8], 'little')
                    if size == 0:
                        break
                    if rel == 0:
                        cores += 1
                    offset += size
                if cores > 0:
                    hw['physical_cores'] = cores
    except (OSError, AttributeError, ValueError):
        pass
    return hw


def environment_info(args):
    numpy_cfg = capture_info(np.show_config)
    info = dict(os=platform.platform(), architecture=platform.machine(),
                processor=platform.processor(), logical_cpus=os.cpu_count(),
                python=sys.version, python_executable=sys.executable,
                numpy=np.__version__, numpy_config=numpy_cfg,
                blas=parse_blas_summary(numpy_cfg),
                requested_threads=args.threads,
                thread_environment={k: os.environ.get(k) for k in THREAD_VARS},
                power_mode=args.power_mode, power_source=args.power_source,
                execution_environment=args.environment, device_label=args.device_label,
                cpu_allocation=args.cpu_allocation, memory_allocation=args.memory_allocation,
                intermediate_precision_declaration=args.intermediate_precision)
    if hasattr(np, 'show_runtime'):
        info['numpy_runtime'] = capture_info(np.show_runtime)
    if hasattr(os, 'sched_getaffinity'):
        info['available_cpu_ids'] = sorted(os.sched_getaffinity(0))
    if os.name == 'nt':
        info.update(windows_native_hardware_info())
        # 读取当前 Python 进程的亲和性，而不是辅助 PowerShell 进程的亲和性。
        try:
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE,
                ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
            kernel.GetProcessAffinityMask.restype = wintypes.BOOL
            process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
            if kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(),
                                            ctypes.byref(process_mask), ctypes.byref(system_mask)):
                info['process_affinity_mask'] = process_mask.value
                info['available_cpu_ids'] = [i for i in range(process_mask.value.bit_length())
                                             if process_mask.value & (1 << i)]
            class PowerStatus(ctypes.Structure):
                _fields_ = [('ac', wintypes.BYTE), ('battery_flags', wintypes.BYTE),
                            ('percent', wintypes.BYTE), ('flags', wintypes.BYTE),
                            ('lifetime', wintypes.DWORD), ('full_lifetime', wintypes.DWORD)]
            power = PowerStatus()
            kernel.GetSystemPowerStatus.argtypes = [ctypes.POINTER(PowerStatus)]
            kernel.GetSystemPowerStatus.restype = wintypes.BOOL
            if kernel.GetSystemPowerStatus(ctypes.byref(power)):
                info['detected_power_source'] = {0: 'battery', 1: 'ac'}.get(power.ac, 'unknown')
        except (OSError, AttributeError, ValueError) as exc:
            info['windows_runtime_info_error'] = str(exc)
        # 使用系统自带 PowerShell 读取设备信息；读取失败时已有原生 Win32 兜底。
        command = ('$c=Get-CimInstance Win32_Processor; '
                   '$m=Get-CimInstance Win32_ComputerSystem; '
                   '[pscustomobject]@{cpu=@($c|Select-Object Name,Architecture,'
                   'NumberOfCores,NumberOfLogicalProcessors);'
                   'ram_bytes=$m.TotalPhysicalMemory;'
                   'affinity_mask=([System.Diagnostics.Process]::GetCurrentProcess()).ProcessorAffinity.ToInt64()}'
                   '|ConvertTo-Json -Depth 4 -Compress')
        try:
            result = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', command],
                                    stdin=subprocess.DEVNULL,
                                    capture_output=True, text=True, errors='replace', timeout=15, check=True)
            win_dev = json.loads(result.stdout)
            info['windows_device'] = win_dev
            cpus = win_dev.get('cpu') or []
            if cpus and not info.get('cpu_model') and cpus[0].get('Name'):
                info['cpu_model'] = str(cpus[0]['Name']).strip()
            if cpus and not info.get('physical_cores') and cpus[0].get('NumberOfCores'):
                info['physical_cores'] = int(sum(c.get('NumberOfCores', 0) for c in cpus))
            if not info.get('ram_bytes') and win_dev.get('ram_bytes'):
                info['ram_bytes'] = int(win_dev['ram_bytes'])
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            info['device_info_error'] = str(exc)
        try:
            result = subprocess.run(['powercfg', '/getactivescheme'], stdin=subprocess.DEVNULL,
                                    capture_output=True,
                                    text=True, errors='replace', timeout=5, check=True)
            info['detected_power_scheme'] = result.stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            info['power_detection_error'] = str(exc)
    elif sys.platform.startswith('linux'):
        try:
            cpuinfo = Path('/proc/cpuinfo').read_text()
            cpus = [dict(line.split(':', 1) for line in block.splitlines() if ':' in line)
                    for block in cpuinfo.split('\n\n') if block.strip()]
            cpus = [{k.strip(): v.strip() for k, v in cpu.items()} for cpu in cpus]
            info['cpu_model'] = cpus[0].get('model name', info['processor'])
            pairs = {(cpu.get('physical id'), cpu.get('core id')) for cpu in cpus
                     if 'physical id' in cpu and 'core id' in cpu}
            info['physical_cores'] = len(pairs) if pairs else None
            for line in Path('/proc/meminfo').read_text().splitlines():
                if line.startswith('MemTotal:'):
                    info['ram_bytes'] = int(line.split()[1]) * 1024
        except (OSError, IndexError, ValueError):
            pass
    return info


THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
               'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')


def load_implementation(path, function_name, label):
    """按文件路径加载函数，记录完整文件哈希；导入耗时不计入基准。"""
    path = path.resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    module_name = '_sdpa_evaluation_' + label + '_' + digest[:16]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'无法加载 Python 文件：{path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    function = getattr(module, function_name, None)
    if not callable(function):
        raise ValueError(f'{path} 中找不到可调用的 {function_name} 函数')
    metadata = dict(path=str(path), function=function_name, sha256=digest)
    # 注释、空行和换行符不同不代表计算发生了改变。
    with tokenize.open(path) as stream:
        tree = ast.parse(stream.read(), filename=str(path))
    metadata['module_ast_sha256'] = hashlib.sha256(ast.dump(tree).encode('utf-8')).hexdigest()
    try:
        import inspect
        metadata['function_source_sha256'] = hashlib.sha256(
            inspect.getsource(function).encode('utf-8')).hexdigest()
    except (OSError, TypeError):
        pass
    try:
        result = subprocess.run(['git', '-C', str(path.parent), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, timeout=3, check=True)
        metadata['git_commit'] = result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        metadata['git_commit'] = None
    return function, metadata


def case_seed(base, phase, name, repetition=0):
    """用例种子不受列表位置、quick 开关和测量次数影响。"""
    key = f'{base}:{phase}:{name}:{repetition}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little')


def input_metadata(q, k, v, kwargs):
    mask = kwargs['attn_mask']
    return dict(shapes=[list(a.shape) for a in (q, k, v)],
                strides=[list(a.strides) for a in (q, k, v)],
                mask_shape=None if mask is None else list(mask.shape),
                mask_dtype=None if mask is None else str(mask.dtype),
                mask_strides=None if mask is None else list(mask.strides),
                is_causal=kwargs['is_causal'], scale=kwargs['scale'],
                effective_scale=1 / np.sqrt(q.shape[-1]) if kwargs['scale'] is None else kwargs['scale'])


def error_record(exc):
    return dict(type=type(exc).__name__, message=str(exc),
                details=getattr(exc, 'details', {}), elapsed_ns=getattr(exc, 'elapsed_ns', None),
                traceback=traceback.format_exc())


def json_ready(value):
    """JSON 中以字符串记录掩码参数 -inf，不写入非标准 NaN/Infinity 数字。"""
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if np is not None and isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def timing_statistics(raw_ns):
    values = np.asarray(raw_ns, dtype=np.float64) / 1_000_000
    median = float(np.median(values))
    return dict(median_ms=median, min_ms=float(values.min()), max_ms=float(values.max()))


def compare_timings(entry):
    """按文档定义报告中位耗时比，不附加自定的性能评分或波动阈值。"""
    baseline = entry['results']['baseline']
    target = entry['results']['target']
    ratio = baseline['median_ms'] / target['median_ms']
    entry.update(speedup=ratio, comparison_valid=True)


def run_call(function, inputs, expected, fully_masked, saved, measured):
    """计时边界内仅包含完整函数调用；检查、记录及输出均在边界外。"""
    q, k, v, kwargs = inputs
    if measured:
        start = time.perf_counter_ns()
        try:
            actual = function(q, k, v, **kwargs)
        except Exception as exc:
            exc.elapsed_ns = time.perf_counter_ns() - start
            raise
        elapsed = time.perf_counter_ns() - start
    else:
        actual = function(q, k, v, **kwargs)
        elapsed = None
    try:
        metrics = check_output(actual, expected, fully_masked, saved)
    except Exception as exc:
        exc.elapsed_ns = elapsed
        raise
    return elapsed, metrics


def save_report(output, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    # 同目录原子替换，避免异常中断时留下半个 JSON。
    temporary = output.with_name(output.name + f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(json_ready(report), ensure_ascii=False, indent=2,
                                        allow_nan=False), encoding='utf-8')
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_summary(report):
    """汇总正确性、数值误差与成对中位加速比，便于终端和可视化展示。"""
    correctness = report.get('correctness', [])
    summary = dict(
        correctness_passed=sum(1 for c in correctness if c.get('passed')),
        correctness_total=len(correctness),
        performance_count=len(report.get('performance', [])),
        memory_count=len(report.get('memory', [])),
    )
    abs_errs, tol_ratios = [], []
    for c in correctness:
        t = c.get('results', {}).get('target', {})
        if t.get('passed'):
            if 'max_abs_error' in t:
                abs_errs.append(float(t['max_abs_error']))
            if 'max_error_to_tolerance' in t:
                tol_ratios.append(float(t['max_error_to_tolerance']))
    if abs_errs:
        summary['target_max_abs_error'] = max(abs_errs)
    if tol_ratios:
        summary['target_max_error_to_tolerance'] = max(tol_ratios)

    perf = report.get('performance', [])
    if report.get('comparison_valid') and perf:
        valid = [(e['case']['name'], float(e['speedup']))
                 for e in perf if e.get('comparison_valid') and e.get('speedup')]
        if valid:
            vals = [v for _, v in valid]
            summary['geomean_speedup'] = math.exp(sum(math.log(v) for v in vals) / len(vals))
            sorted_vals = sorted(vals)
            mid = len(sorted_vals) // 2
            summary['median_speedup'] = (
                sorted_vals[mid] if len(sorted_vals) % 2
                else 0.5 * (sorted_vals[mid - 1] + sorted_vals[mid])
            )
            min_case, min_val = min(valid, key=lambda x: x[1])
            max_case, max_val = max(valid, key=lambda x: x[1])
            summary['min_speedup'] = min_val
            summary['min_speedup_case'] = min_case
            summary['max_speedup'] = max_val
            summary['max_speedup_case'] = max_case
            summary['total_baseline_median_ms'] = sum(
                float(e['results']['baseline']['median_ms']) for e in perf)
            summary['total_target_median_ms'] = sum(
                float(e['results']['target']['median_ms']) for e in perf)
    return summary


def render_html_report(report):
    """生成零外部依赖的单文件交互式 HTML 可视化报告（离线可用，支持打印导出 PDF）。"""
    data = json_ready(report)
    if 'summary' not in data or not data['summary']:
        data['summary'] = build_summary(data)
    payload_json = json.dumps(data, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    title = 'SDPA 评测可视化报告'
    target_meta = data.get('implementations', {}).get('target', {})
    if target_meta.get('path'):
        title += f" - {Path(target_meta['path']).name}"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #f6f8fb;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --good: #059669;
    --warn: #d97706;
    --bad: #dc2626;
    --base: #64748b;
    --target: #2563eb;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1240px; margin: 0 auto; }}
  .topbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 16px; margin-bottom: 20px;
  }}
  .title-wrap h1 {{ margin: 0; font-size: 24px; font-weight: 700; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 4px; }}
  .actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .btn {{
    padding: 8px 14px; border: 1px solid var(--border); border-radius: 8px;
    background: var(--card); color: var(--text); cursor: pointer; font-size: 13px; font-weight: 500;
  }}
  .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .btn.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .btn.primary:hover {{ opacity: 0.92; color: #fff; }}
  .badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    vertical-align: middle; margin-left: 8px;
  }}
  .badge.passed {{ background: #dcfce7; color: #166534; }}
  .badge.failed {{ background: #fee2e2; color: #991b1b; }}
  .badge.interrupted {{ background: #fef3c7; color: #92400e; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 14px; margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }}
  .kpi .value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
  .kpi .hint {{ font-size: 12px; color: var(--muted); margin-top: 4px; word-break: break-all; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }}
  .card-header {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 14px;
  }}
  .card h2 {{ margin: 0; font-size: 17px; font-weight: 600; }}
  .controls {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; font-size: 13px; }}
  .seg {{
    display: inline-flex; border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
  }}
  .seg button {{
    border: 0; background: transparent; padding: 5px 12px; font-size: 12px; cursor: pointer; color: var(--muted);
  }}
  .seg button.active {{ background: var(--accent); color: #fff; font-weight: 600; }}
  select, input[type="text"] {{
    padding: 6px 10px; border: 1px solid var(--border); border-radius: 8px; font-size: 13px; background: #fff;
  }}
  .env-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px 20px;
    font-size: 13px;
  }}
  .env-item {{ display: flex; flex-direction: column; padding: 6px 0; border-bottom: 1px dashed #eef2f7; }}
  .env-item .k {{ color: var(--muted); font-size: 12px; }}
  .env-item .v {{ font-weight: 500; word-break: break-all; }}
  .cmd-box {{
    margin-top: 12px; padding: 10px 12px; background: #0f172a; color: #e2e8f0; border-radius: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12px;
    overflow-x: auto; white-space: pre-wrap; word-break: break-all;
  }}
  .notes {{
    margin-top: 12px; padding: 10px 14px; background: #fffbeb; border: 1px solid #fde68a;
    border-radius: 8px; font-size: 12.5px; color: #92400e;
  }}
  .notes ul {{ margin: 4px 0 0 18px; padding: 0; }}
  .chart-wrap {{ width: 100%; overflow-x: auto; }}
  svg {{ display: block; }}
  .legend {{ display: flex; gap: 16px; font-size: 12px; color: var(--muted); align-items: center; }}
  .dot {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; margin-right: 5px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; position: sticky; top: 0; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr:hover td {{ background: #f8fafc; }}
  .table-scroll {{ max-height: 460px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }}
  .sp-good {{ color: var(--good); font-weight: 700; }}
  .sp-bad {{ color: var(--bad); font-weight: 700; }}
  .tooltip {{
    position: fixed; pointer-events: none; background: rgba(15, 23, 42, 0.94); color: #fff;
    padding: 8px 11px; border-radius: 8px; font-size: 12px; line-height: 1.45;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.25); opacity: 0; transition: opacity 0.12s; z-index: 999;
    max-width: 320px;
  }}
  .footnote {{ font-size: 12px; color: var(--muted); margin-top: 8px; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .actions, .controls {{ display: none !important; }}
    .card {{ box-shadow: none; break-inside: avoid; }}
    .table-scroll {{ max-height: none; overflow: visible; }}
  }}
</style>
</head>
<body>
<div class="container" id="app"></div>
<div class="tooltip" id="tooltip"></div>
<script id="report-data" type="application/json">{payload_json}</script>
<script>
(function() {{
  const R = JSON.parse(document.getElementById('report-data').textContent);
  const app = document.getElementById('app');
  const tip = document.getElementById('tooltip');
  const paired = R.mode === 'paired';
  const perf = R.performance || [];
  const corr = R.correctness || [];
  const mem = R.memory || [];
  const env = R.environment || {{}};
  const sum = R.summary || {{}};
  const set = R.settings || {{}};

  function esc(s) {{
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }}
  function fmtMs(v) {{ return v == null ? '-' : Number(v).toFixed(4); }}
  function fmtSp(v) {{ return v == null ? '-' : Number(v).toFixed(3) + 'x'; }}
  function showTip(ev, htmlText) {{
    tip.innerHTML = htmlText;
    tip.style.opacity = '1';
    const x = Math.min(window.innerWidth - 340, ev.clientX + 14);
    const y = Math.min(window.innerHeight - 160, ev.clientY + 14);
    tip.style.left = Math.max(8, x) + 'px';
    tip.style.top = Math.max(8, y) + 'px';
  }}
  function hideTip() {{ tip.style.opacity = '0'; }}

  const statusText = R.status === 'passed' ? '全部通过' : (R.status === 'interrupted' ? '已中断' : '未通过');
  const targetName = (R.implementations.target && R.implementations.target.path)
    ? R.implementations.target.path.split(/[\\\\/]/).pop() : 'target';
  const baseName = (R.implementations.baseline && R.implementations.baseline.path)
    ? R.implementations.baseline.path.split(/[\\\\/]/).pop() : 'baseline';

  const cpuName = env.cpu_model || (env.windows_device && env.windows_device.cpu && env.windows_device.cpu[0] && env.windows_device.cpu[0].Name) || env.processor || '未知';
  const ramText = env.ram_bytes ? (env.ram_bytes / (1024 ** 3)).toFixed(1) + ' GiB' : '未知';
  const blasText = env.blas ? [env.blas.name, env.blas.version].filter(Boolean).join(' ') : '见 numpy_config';
  const threadEnvText = env.thread_environment
    ? Object.entries(env.thread_environment).map(([k, v]) => k + '=' + (v || 'unset')).join(', ') : '-';
  const poolText = (env.threadpools || []).map(p => (p.internal_api || p.user_api || 'pool') + ':' + p.num_threads).join(', ') || '未检测到 threadpoolctl';
  const cmdText = (R.command || []).join(' ');

  // 1. Header & KPIs
  let htmlOut = `
    <div class="topbar">
      <div class="title-wrap">
        <h1>SDPA 算子评测可视化报告 <span class="badge ${{esc(R.status)}}">${{esc(statusText)}}</span></h1>
        <div class="subtitle">待测实现：<b>${{esc(targetName)}}</b>${{paired ? ' vs 对照基线：<b>' + esc(baseName) + '</b>' : ''}} · 评测时间：${{esc(R.timestamp || '')}}</div>
      </div>
      <div class="actions">
        <button class="btn" id="btn-csv">导出性能 CSV</button>
        <button class="btn primary" onclick="window.print()">打印 / 导出 PDF</button>
      </div>
    </div>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">正确性通过</div>
        <div class="value" style="color:${{sum.correctness_passed === sum.correctness_total ? 'var(--good)' : 'var(--bad)'}}">${{sum.correctness_passed ?? 0}} / ${{sum.correctness_total ?? corr.length}}</div>
        <div class="hint">独立 float64 参考，容差 1e-4 + 1e-3|ref|</div>
      </div>
      <div class="kpi">
        <div class="label">${{paired ? '几何平均加速比' : '性能用例数'}}</div>
        <div class="value" style="color:${{(sum.geomean_speedup || 0) >= 1 ? 'var(--good)' : 'var(--text)'}}">${{paired ? fmtSp(sum.geomean_speedup) : perf.length}}</div>
        <div class="hint">${{paired && sum.median_speedup ? '中位加速比 ' + fmtSp(sum.median_speedup) : '单实现基准模式'}}</div>
      </div>
      <div class="kpi">
        <div class="label">${{paired ? '最高 / 最低加速比' : '总中位耗时'}}</div>
        <div class="value">${{paired ? (sum.max_speedup ? fmtSp(sum.max_speedup) : '-') : (perf.reduce((a, e) => a + (e.results.target.median_ms || 0), 0).toFixed(2) + ' ms')}}</div>
        <div class="hint">${{paired && sum.min_speedup ? '最低 ' + fmtSp(sum.min_speedup) + ' (' + esc(sum.min_speedup_case) + ')' : '所有性能用例中位数之和'}}</div>
      </div>
      <div class="kpi">
        <div class="label">最大误差 / 容差比</div>
        <div class="value">${{sum.target_max_error_to_tolerance != null ? sum.target_max_error_to_tolerance.toFixed(4) : '-'}}</div>
        <div class="hint">${{sum.target_max_abs_error != null ? '最大绝对误差 ' + sum.target_max_abs_error.toExponential(2) + ' (<= 1.0 通过)' : ''}}</div>
      </div>
      <div class="kpi">
        <div class="label">测试配置</div>
        <div class="value">${{env.requested_threads ?? '-'}} 线程</div>
        <div class="hint">预热 ${{set.warmup ?? '-'}} 次 / 测量 ${{set.repeat ?? '-'}} 次 / 种子 ${{set.seed ?? '-'}}</div>
      </div>
    </div>
  `;

  // 2. Environment & Compliance panel
  htmlOut += `
    <div class="card">
      <div class="card-header">
        <h2>1. 设备环境与合规声明（同一物理机公平测量）</h2>
        <button class="btn" id="btn-copy-cmd">复制复现命令</button>
      </div>
      <div class="env-grid">
        <div class="env-item"><span class="k">CPU 型号 / 架构</span><span class="v">${{esc(cpuName)}} (${{esc(env.architecture || '-')}})</span></div>
        <div class="env-item"><span class="k">核心与内存</span><span class="v">${{env.physical_cores ?? '?'}} 物理核 / ${{env.logical_cpus ?? '?'}} 逻辑线程 · ${{esc(ramText)}} RAM</span></div>
        <div class="env-item"><span class="k">操作系统</span><span class="v">${{esc(env.os || '-')}}</span></div>
        <div class="env-item"><span class="k">Python / NumPy</span><span class="v">Python ${{esc((env.python || '').split(' ')[0])}} / NumPy ${{esc(env.numpy || '-')}}</span></div>
        <div class="env-item"><span class="k">BLAS 实现</span><span class="v">${{esc(blasText)}}</span></div>
        <div class="env-item"><span class="k">线程控制 / 实际后端线程</span><span class="v">${{esc(R.thread_control || '-')}} · ${{esc(poolText)}}</span></div>
        <div class="env-item"><span class="k">电源模式 / 供电来源 / 运行环境</span><span class="v">${{esc(env.power_mode)}} / ${{esc(env.power_source)}} (检测: ${{esc(env.detected_power_source || '-')}}) / ${{esc(env.execution_environment)}}</span></div>
        <div class="env-item"><span class="k">设备标签 / 中间精度声明</span><span class="v">${{esc(env.device_label || '-')}} · ${{esc(env.intermediate_precision_declaration || '未声明')}}</span></div>
        <div class="env-item"><span class="k">待测代码 SHA-256 / Git</span><span class="v">${{esc((R.implementations.target && R.implementations.target.sha256 || '').slice(0, 16))}}... · ${{esc(R.implementations.target && R.implementations.target.git_commit || '无 git')}}</span></div>
        ${{paired ? `<div class="env-item"><span class="k">基线代码 SHA-256</span><span class="v">${{esc((R.implementations.baseline && R.implementations.baseline.sha256 || '').slice(0, 16))}}...</span></div>` : ''}}
        <div class="env-item"><span class="k">线程环境变量</span><span class="v">${{esc(threadEnvText)}}</span></div>
      </div>
      <div class="cmd-box">${{esc(cmdText)}}</div>
      ${{(R.notes && R.notes.length) ? `<div class="notes"><b>注意事项与合规提示：</b><ul>${{R.notes.map(n => '<li>' + esc(n) + '</li>').join('')}}</ul></div>` : ''}}
    </div>
  `;

  // 3. Speedup chart (paired only)
  if (paired && perf.length) {{
    htmlOut += `
      <div class="card">
        <div class="card-header">
          <h2>2. 各性能用例加速比（基线中位耗时 / 待测中位耗时）</h2>
          <div class="legend">
            <span><i class="dot" style="background:var(--good)"></i>加速 (&ge; 1.0x)</span>
            <span><i class="dot" style="background:var(--bad)"></i>回退 (&lt; 1.0x)</span>
            <span>虚线 = 1.0x 基线</span>
          </div>
        </div>
        <div class="chart-wrap" id="chart-speedup"></div>
      </div>
    `;
  }}

  // 4. Latency comparison chart
  if (perf.length) {{
    htmlOut += `
      <div class="card">
        <div class="card-header">
          <h2>${{paired ? '3' : '2'}}. 中位耗时对比与波动范围（ms，含 min–max 误差棒）</h2>
          <div class="controls">
            <div class="legend">
              ${{paired ? '<span><i class="dot" style="background:var(--base)"></i>基线</span>' : ''}}
              <span><i class="dot" style="background:var(--target)"></i>待测</span>
            </div>
            <div class="seg" id="scale-toggle">
              <button data-scale="log" class="active">对数坐标 (Log)</button>
              <button data-scale="linear">线性坐标 (Linear)</button>
            </div>
          </div>
        </div>
        <div class="chart-wrap" id="chart-latency"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <h2>${{paired ? '4' : '3'}}. 逐次原始耗时分布（核查波动与交替顺序）</h2>
          <div class="controls">
            <label for="case-select">选择用例：</label>
            <select id="case-select">${{perf.map((e, i) => `<option value="${{i}}">${{String(i + 1).padStart(2, '0')}} · ${{esc(e.case.name)}} [${{e.case.shape.join(',')}}]</option>`).join('')}}</select>
          </div>
        </div>
        <div class="chart-wrap" id="chart-raw"></div>
        <div class="footnote">每个点对应一次正式测量（共 ${{set.repeat ?? '-'}} 次），基线先与待测先严格交替执行。</div>
      </div>
    `;
  }}

  // 5. Memory chart
  if (mem.length) {{
    htmlOut += `
      <div class="card">
        <div class="card-header">
          <h2>独立进程内存高水位对比（MiB，冷调用中位数）</h2>
          <div class="legend">
            ${{paired ? '<span><i class="dot" style="background:var(--base)"></i>基线结束峰</span>' : ''}}
            <span><i class="dot" style="background:var(--target)"></i>待测结束峰</span>
          </div>
        </div>
        <div class="chart-wrap" id="chart-memory"></div>
        <div class="footnote">口径：独立新进程冷调用，操作系统维护的进程累计高水位（含解释器、NumPy/BLAS、输入与输出），不作“结束峰-准备峰”的伪差值推断。</div>
      </div>
    `;
  }}

  // 6. Numerical error chart
  if (corr.length) {{
    htmlOut += `
      <div class="card">
        <div class="card-header">
          <h2>正确性校验：50 组用例误差 / 容差比分布（<= 1.0 为通过）</h2>
        </div>
        <div class="chart-wrap" id="chart-error"></div>
      </div>
    `;
  }}

  // 7. Full performance table
  if (perf.length) {{
    htmlOut += `
      <div class="card">
        <div class="card-header">
          <h2>性能详细数据表</h2>
          <input type="text" id="perf-filter" placeholder="筛选用例名或形状...">
        </div>
        <div class="table-scroll">
          <table id="perf-table">
            <thead>
              <tr>
                <th>#</th><th>用例名</th><th>形状 (B,H,Lq,Lk,D,Dv)</th><th>掩码 / 因果</th>
                ${{paired ? '<th class="num">基线中位(ms)</th><th class="num">基线范围(ms)</th>' : ''}}
                <th class="num">待测中位(ms)</th><th class="num">待测范围(ms)</th>
                ${{paired ? '<th class="num">加速比</th>' : ''}}
              </tr>
            </thead>
            <tbody>
              ${{perf.map((e, i) => {{
                const c = e.case;
                const flags = [c.causal ? 'causal' : '', c.mask && c.mask !== 'none' ? c.mask : '', c.noncontiguous ? 'noncontig' : ''].filter(Boolean).join(', ') || 'none';
                const t = e.results.target;
                const b = paired ? e.results.baseline : null;
                const spCls = e.speedup >= 1 ? 'sp-good' : 'sp-bad';
                return `<tr data-search="${{esc((c.name + ' ' + c.shape.join(',') + ' ' + flags).toLowerCase())}}">
                  <td>${{String(i + 1).padStart(2, '0')}}</td>
                  <td><b>${{esc(c.name)}}</b></td>
                  <td><code>${{esc(c.shape.join(', '))}}</code></td>
                  <td>${{esc(flags)}}</td>
                  ${{paired ? `<td class="num">${{fmtMs(b.median_ms)}}</td><td class="num">${{fmtMs(b.min_ms)}} ~ ${{fmtMs(b.max_ms)}}</td>` : ''}}
                  <td class="num">${{fmtMs(t.median_ms)}}</td>
                  <td class="num">${{fmtMs(t.min_ms)}} ~ ${{fmtMs(t.max_ms)}}</td>
                  ${{paired ? `<td class="num ${{spCls}}">${{fmtSp(e.speedup)}}</td>` : ''}}
                </tr>`;
              }}).join('')}}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }}

  app.innerHTML = htmlOut;

  // Bind buttons
  const copyBtn = document.getElementById('btn-copy-cmd');
  if (copyBtn) {{
    copyBtn.onclick = () => {{
      navigator.clipboard && navigator.clipboard.writeText(cmdText);
      copyBtn.textContent = '已复制';
      setTimeout(() => copyBtn.textContent = '复制复现命令', 1500);
    }};
  }}
  const csvBtn = document.getElementById('btn-csv');
  if (csvBtn) {{
    csvBtn.onclick = () => {{
      const cols = paired
        ? ['index','case','shape','causal','mask','baseline_median_ms','baseline_min_ms','baseline_max_ms','target_median_ms','target_min_ms','target_max_ms','speedup']
        : ['index','case','shape','causal','mask','target_median_ms','target_min_ms','target_max_ms'];
      const lines = [cols.join(',')];
      perf.forEach((e, i) => {{
        const c = e.case, t = e.results.target, b = e.results.baseline;
        const row = paired
          ? [i+1, c.name, '"' + c.shape.join('x') + '"', !!c.causal, c.mask || 'none', b.median_ms, b.min_ms, b.max_ms, t.median_ms, t.min_ms, t.max_ms, e.speedup]
          : [i+1, c.name, '"' + c.shape.join('x') + '"', !!c.causal, c.mask || 'none', t.median_ms, t.min_ms, t.max_ms];
        lines.push(row.join(','));
      }});
      const blob = new Blob(['\\ufeff' + lines.join('\\n')], {{ type: 'text/csv;charset=utf-8;' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'sdpa_benchmark_summary.csv';
      a.click();
    }};
  }}
  const filterInput = document.getElementById('perf-filter');
  if (filterInput) {{
    filterInput.oninput = () => {{
      const q = filterInput.value.trim().toLowerCase();
      document.querySelectorAll('#perf-table tbody tr').forEach(tr => {{
        tr.style.display = (!q || tr.dataset.search.includes(q)) ? '' : 'none';
      }});
    }};
  }}

  // SVG helper
  function el(tag, attrs, text) {{
    const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
    if (text != null) n.textContent = text;
    return n;
  }}

  // Chart 1: Speedup horizontal bars
  if (paired && perf.length) {{
    const wrap = document.getElementById('chart-speedup');
    const rowH = 28, padL = 225, padR = 75, padT = 16, padB = 34;
    const W = 1120, H = padT + perf.length * rowH + padB;
    const plotW = W - padL - padR;
    const maxSp = Math.max(1.25, ...perf.map(e => e.speedup || 0)) * 1.08;
    const svg = el('svg', {{ viewBox: `0 0 ${{W}} ${{H}}`, width: '100%' }});
    // Grid ticks
    const ticks = 5;
    for (let i = 0; i <= ticks; i++) {{
      const val = (maxSp * i) / ticks;
      const x = padL + (val / maxSp) * plotW;
      svg.appendChild(el('line', {{ x1: x, y1: padT, x2: x, y2: H - padB, stroke: '#e2e8f0', 'stroke-width': 1 }}));
      svg.appendChild(el('text', {{ x, y: H - 12, 'text-anchor': 'middle', fill: '#64748b', 'font-size': 11 }}, val.toFixed(1) + 'x'));
    }}
    // 1.0x reference line
    const x1 = padL + (1.0 / maxSp) * plotW;
    svg.appendChild(el('line', {{ x1, y1: padT - 4, x2: x1, y2: H - padB + 4, stroke: '#0f172a', 'stroke-width': 1.4, 'stroke-dasharray': '4,3' }}));
    perf.forEach((e, i) => {{
      const y = padT + i * rowH;
      const sp = e.speedup || 0;
      const bw = Math.max(2, (sp / maxSp) * plotW);
      const color = sp >= 1.0 ? '#059669' : '#dc2626';
      svg.appendChild(el('text', {{ x: padL - 10, y: y + 18, 'text-anchor': 'end', fill: '#334155', 'font-size': 12 }}, `${{String(i + 1).padStart(2, '0')}} ${{e.case.name}}`));
      const bar = el('rect', {{ x: padL, y: y + 5, width: bw, height: 18, rx: 4, fill: color, opacity: 0.88, style: 'cursor:pointer' }});
      bar.onmousemove = ev => showTip(ev, `<b>${{esc(e.case.name)}}</b><br>形状: [${{e.case.shape.join(', ')}}]<br>基线中位: ${{fmtMs(e.results.baseline.median_ms)}} ms<br>待测中位: ${{fmtMs(e.results.target.median_ms)}} ms<br>加速比: <b>${{fmtSp(sp)}}</b>`);
      bar.onmouseleave = hideTip;
      svg.appendChild(bar);
      svg.appendChild(el('text', {{ x: padL + bw + 7, y: y + 18, fill: color, 'font-size': 12, 'font-weight': 600 }}, fmtSp(sp)));
    }});
    wrap.appendChild(svg);
  }}

  // Chart 2: Latency comparison (Log / Linear toggle)
  function drawLatency(scaleMode) {{
    const wrap = document.getElementById('chart-latency');
    if (!wrap || !perf.length) return;
    wrap.innerHTML = '';
    const W = 1120, H = 370, padL = 62, padR = 24, padT = 20, padB = 98;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const allVals = [];
    perf.forEach(e => {{
      allVals.push(e.results.target.max_ms, e.results.target.min_ms);
      if (paired) allVals.push(e.results.baseline.max_ms, e.results.baseline.min_ms);
    }});
    const maxV = Math.max(...allVals, 0.01) * 1.15;
    const minPos = Math.max(0.005, Math.min(...allVals.filter(v => v > 0)) * 0.7);
    function yPos(v) {{
      if (scaleMode === 'log') {{
        const lv = Math.log10(Math.max(v, minPos));
        const lmin = Math.log10(minPos), lmax = Math.log10(maxV);
        return padT + plotH * (1 - (lv - lmin) / (lmax - lmin));
      }}
      return padT + plotH * (1 - v / maxV);
    }}
    const svg = el('svg', {{ viewBox: `0 0 ${{W}} ${{H}}`, width: '100%' }});
    // Y grid
    if (scaleMode === 'log') {{
      const pMin = Math.floor(Math.log10(minPos)), pMax = Math.ceil(Math.log10(maxV));
      for (let p = pMin; p <= pMax; p++) {{
        const v = Math.pow(10, p);
        if (v < minPos * 0.99 || v > maxV * 1.01) continue;
        const y = yPos(v);
        svg.appendChild(el('line', {{ x1: padL, y1: y, x2: W - padR, y2: y, stroke: '#e2e8f0' }}));
        svg.appendChild(el('text', {{ x: padL - 8, y: y + 4, 'text-anchor': 'end', fill: '#64748b', 'font-size': 11 }}, v >= 1 ? v.toFixed(0) : v.toString()));
      }}
    }} else {{
      for (let i = 0; i <= 5; i++) {{
        const v = (maxV * i) / 5;
        const y = yPos(v);
        svg.appendChild(el('line', {{ x1: padL, y1: y, x2: W - padR, y2: y, stroke: '#e2e8f0' }}));
        svg.appendChild(el('text', {{ x: padL - 8, y: y + 4, 'text-anchor': 'end', fill: '#64748b', 'font-size': 11 }}, v.toFixed(1)));
      }}
    }}
    const grpW = plotW / perf.length;
    const barW = paired ? Math.min(18, grpW * 0.34) : Math.min(26, grpW * 0.55);
    perf.forEach((e, i) => {{
      const cx = padL + (i + 0.5) * grpW;
      const items = paired
        ? [{{ r: e.results.baseline, col: '#64748b', dx: -barW * 0.55, tag: '基线' }},
           {{ r: e.results.target, col: '#2563eb', dx: barW * 0.55, tag: '待测' }}]
        : [{{ r: e.results.target, col: '#2563eb', dx: 0, tag: '待测' }}];
      items.forEach(it => {{
        const x = cx + it.dx - barW / 2;
        const y = yPos(it.r.median_ms);
        const h = Math.max(2, padT + plotH - y);
        const rect = el('rect', {{ x, y, width: barW, height: h, rx: 3, fill: it.col, opacity: 0.88, style: 'cursor:pointer' }});
        rect.onmousemove = ev => showTip(ev, `<b>${{esc(e.case.name)}} · ${{it.tag}}</b><br>中位: ${{fmtMs(it.r.median_ms)}} ms<br>最小: ${{fmtMs(it.r.min_ms)}} ms<br>最大: ${{fmtMs(it.r.max_ms)}} ms`);
        rect.onmouseleave = hideTip;
        svg.appendChild(rect);
        // Error bar (min..max)
        const yMin = yPos(it.r.min_ms), yMax = yPos(it.r.max_ms);
        svg.appendChild(el('line', {{ x1: cx + it.dx, y1: yMax, x2: cx + it.dx, y2: yMin, stroke: '#0f172a', 'stroke-width': 1.2 }}));
      }});
      const lbl = el('text', {{ x: cx, y: padT + plotH + 12, 'text-anchor': 'end', fill: '#475569', 'font-size': 10.5, transform: `rotate(-38 ${{cx}} ${{padT + plotH + 12}})` }}, `${{String(i + 1).padStart(2, '0')}} ${{e.case.name}}`);
      svg.appendChild(lbl);
    }});
    wrap.appendChild(svg);
  }}
  drawLatency('log');
  document.querySelectorAll('#scale-toggle button').forEach(btn => {{
    btn.onclick = () => {{
      document.querySelectorAll('#scale-toggle button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      drawLatency(btn.dataset.scale);
    }};
  }});

  // Chart 3: Raw repetition scatter
  function drawRaw(idx) {{
    const wrap = document.getElementById('chart-raw');
    if (!wrap || !perf[idx]) return;
    wrap.innerHTML = '';
    const e = perf[idx];
    const tRaw = e.results.target.raw_ms || [];
    const bRaw = paired ? (e.results.baseline.raw_ms || []) : [];
    const n = tRaw.length;
    if (!n) return;
    const W = 1120, H = 250, padL = 62, padR = 24, padT = 18, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const all = tRaw.concat(bRaw);
    const minV = Math.min(...all) * 0.92, maxV = Math.max(...all) * 1.08;
    const span = Math.max(1e-6, maxV - minV);
    const xPos = i => padL + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
    const yPos = v => padT + plotH * (1 - (v - minV) / span);
    const svg = el('svg', {{ viewBox: `0 0 ${{W}} ${{H}}`, width: '100%' }});
    for (let i = 0; i <= 4; i++) {{
      const v = minV + (span * i) / 4;
      const y = yPos(v);
      svg.appendChild(el('line', {{ x1: padL, y1: y, x2: W - padR, y2: y, stroke: '#e2e8f0' }}));
      svg.appendChild(el('text', {{ x: padL - 8, y: y + 4, 'text-anchor': 'end', fill: '#64748b', 'font-size': 11 }}, v.toFixed(3)));
    }}
    function plotSeries(arr, color, tag) {{
      const pts = arr.map((v, i) => `${{xPos(i)}},${{yPos(v)}}`).join(' ');
      svg.appendChild(el('polyline', {{ fill: 'none', stroke: color, 'stroke-width': 1.8, points: pts, opacity: 0.85 }}));
      arr.forEach((v, i) => {{
        const c = el('circle', {{ cx: xPos(i), cy: yPos(v), r: 4, fill: color, style: 'cursor:pointer' }});
        const ord = (e.execution_order && e.execution_order[i]) ? e.execution_order[i].join(' → ') : '-';
        c.onmousemove = ev => showTip(ev, `<b>${{tag}} · 第 ${{i + 1}} 次</b><br>耗时: ${{fmtMs(v)}} ms<br>本轮顺序: ${{esc(ord)}}`);
        c.onmouseleave = hideTip;
        svg.appendChild(c);
      }});
    }}
    if (paired) plotSeries(bRaw, '#64748b', '基线');
    plotSeries(tRaw, '#2563eb', '待测');
    for (let i = 0; i < n; i++) {{
      if (n <= 20 || i % 2 === 0)
        svg.appendChild(el('text', {{ x: xPos(i), y: H - 10, 'text-anchor': 'middle', fill: '#64748b', 'font-size': 10.5 }}, '#' + (i + 1)));
    }}
    wrap.appendChild(svg);
  }}
  const sel = document.getElementById('case-select');
  if (sel) {{
    drawRaw(0);
    sel.onchange = () => drawRaw(Number(sel.value));
  }}

  // Chart 4: Memory highwater
  if (mem.length) {{
    const wrap = document.getElementById('chart-memory');
    const W = 1120, H = 310, padL = 62, padR = 24, padT = 18, padB = 92;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const getMiB = (entry, lbl) => entry.results[lbl].summary.resident_highwater_until_return.median_bytes / (1024 ** 2);
    const maxM = Math.max(...mem.flatMap(e => paired ? [getMiB(e, 'baseline'), getMiB(e, 'target')] : [getMiB(e, 'target')]), 1) * 1.15;
    const svg = el('svg', {{ viewBox: `0 0 ${{W}} ${{H}}`, width: '100%' }});
    for (let i = 0; i <= 4; i++) {{
      const v = (maxM * i) / 4;
      const y = padT + plotH * (1 - v / maxM);
      svg.appendChild(el('line', {{ x1: padL, y1: y, x2: W - padR, y2: y, stroke: '#e2e8f0' }}));
      svg.appendChild(el('text', {{ x: padL - 8, y: y + 4, 'text-anchor': 'end', fill: '#64748b', 'font-size': 11 }}, v.toFixed(0)));
    }}
    const grpW = plotW / mem.length;
    const barW = paired ? Math.min(18, grpW * 0.34) : Math.min(26, grpW * 0.55);
    mem.forEach((e, i) => {{
      const cx = padL + (i + 0.5) * grpW;
      const items = paired
        ? [{{ v: getMiB(e, 'baseline'), col: '#64748b', dx: -barW * 0.55, tag: '基线' }},
           {{ v: getMiB(e, 'target'), col: '#2563eb', dx: barW * 0.55, tag: '待测' }}]
        : [{{ v: getMiB(e, 'target'), col: '#2563eb', dx: 0, tag: '待测' }}];
      items.forEach(it => {{
        const y = padT + plotH * (1 - it.v / maxM);
        const rect = el('rect', {{ x: cx + it.dx - barW / 2, y, width: barW, height: Math.max(2, padT + plotH - y), rx: 3, fill: it.col, opacity: 0.88, style: 'cursor:pointer' }});
        rect.onmousemove = ev => showTip(ev, `<b>${{esc(e.case.name)}} · ${{it.tag}}</b><br>RSS 高水位中位数: ${{it.v.toFixed(2)}} MiB`);
        rect.onmouseleave = hideTip;
        svg.appendChild(rect);
      }});
      svg.appendChild(el('text', {{ x: cx, y: padT + plotH + 12, 'text-anchor': 'end', fill: '#475569', 'font-size': 10.5, transform: `rotate(-38 ${{cx}} ${{padT + plotH + 12}})` }}, e.case.name));
    }});
    wrap.appendChild(svg);
  }}

  // Chart 5: Correctness error-to-tolerance ratio
  if (corr.length) {{
    const wrap = document.getElementById('chart-error');
    const W = 1120, H = 220, padL = 62, padR = 24, padT = 18, padB = 34;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const ratios = corr.map(c => (c.results.target && c.results.target.max_error_to_tolerance) || 0);
    const maxR = Math.max(1.05, ...ratios) * 1.05;
    const yPos = v => padT + plotH * (1 - v / maxR);
    const svg = el('svg', {{ viewBox: `0 0 ${{W}} ${{H}}`, width: '100%' }});
    // Tolerance limit line 1.0
    const yLim = yPos(1.0);
    svg.appendChild(el('line', {{ x1: padL, y1: yLim, x2: W - padR, y2: yLim, stroke: '#dc2626', 'stroke-width': 1.4, 'stroke-dasharray': '5,3' }}));
    svg.appendChild(el('text', {{ x: padL + 6, y: yLim - 5, fill: '#dc2626', 'font-size': 11, 'font-weight': 600 }}, '容差上限 = 1.0'));
    [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {{
      const y = yPos(v);
      svg.appendChild(el('line', {{ x1: padL, y1: y, x2: W - padR, y2: y, stroke: '#e2e8f0' }}));
      svg.appendChild(el('text', {{ x: padL - 8, y: y + 4, 'text-anchor': 'end', fill: '#64748b', 'font-size': 11 }}, v.toFixed(2)));
    }});
    const bw = Math.max(4, plotW / corr.length - 3);
    corr.forEach((c, i) => {{
      const r = ratios[i];
      const ok = c.passed;
      const x = padL + (i + 0.5) * (plotW / corr.length) - bw / 2;
      const y = yPos(r);
      const rect = el('rect', {{ x, y, width: bw, height: Math.max(2, padT + plotH - y), rx: 2, fill: ok ? '#059669' : '#dc2626', opacity: 0.85, style: 'cursor:pointer' }});
      const absE = c.results.target && c.results.target.max_abs_error;
      rect.onmousemove = ev => showTip(ev, `<b>#${{i + 1}} ${{esc(c.case.name)}}</b><br>状态: ${{ok ? 'PASS' : 'FAIL'}}<br>误差/容差比: ${{r.toFixed(6)}}<br>最大绝对误差: ${{absE != null ? absE.toExponential(3) : '-'}}`);
      rect.onmouseleave = hideTip;
      svg.appendChild(rect);
    }});
    svg.appendChild(el('text', {{ x: padL + plotW / 2, y: H - 8, 'text-anchor': 'middle', fill: '#64748b', 'font-size': 11 }}, `全部 ${{corr.length}} 组正确性用例（悬停柱条查看用例名与精确误差）`));
    wrap.appendChild(svg);
  }}
}})();
</script>
</body>
</html>
"""


def save_html_report(html_path, report):
    html_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = html_path.with_name(html_path.name + f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(render_html_report(report), encoding='utf-8')
        os.replace(temporary, html_path)
    finally:
        if temporary.exists():
            temporary.unlink()


class NativeMemoryReader:
    """读取 OS 维护的进程高水位，不做定时采样，也不尝试重置累计峰值。"""

    def __init__(self):
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in (
                        'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                        'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                        'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]
            self.ctypes = ctypes
            self.counters = Counters()
            self.counters.cb = ctypes.sizeof(Counters)
            kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            self.handle = kernel.GetCurrentProcess()
            self.query_affinity = kernel.GetProcessAffinityMask
            self.query_affinity.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                           ctypes.POINTER(ctypes.c_size_t)]
            self.query_affinity.restype = wintypes.BOOL
            self.query = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
            self.query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            self.query.restype = wintypes.BOOL
            self.method = 'Windows GetProcessMemoryInfo / PROCESS_MEMORY_COUNTERS_EX'
        elif sys.platform.startswith('linux'):
            import resource
            self.resource = resource
            self.method = 'Linux getrusage(RUSAGE_SELF).ru_maxrss + /proc/self/status VmRSS'
        else:
            raise NotImplementedError('内存测量目前支持 Windows 和 Linux；其他平台可用 --skip-memory')

    def affinity(self):
        if os.name == 'nt':
            process_mask, system_mask = self.ctypes.c_size_t(), self.ctypes.c_size_t()
            if self.query_affinity(self.handle, self.ctypes.byref(process_mask),
                                   self.ctypes.byref(system_mask)):
                return [i for i in range(process_mask.value.bit_length()) if process_mask.value & (1 << i)]
            return None
        return sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None

    def read(self):
        if os.name == 'nt':
            if not self.query(self.handle, self.ctypes.byref(self.counters), self.counters.cb):
                raise self.ctypes.WinError(self.ctypes.get_last_error())
            c = self.counters
            return dict(resident_bytes=int(c.WorkingSetSize),
                        peak_resident_bytes=int(c.PeakWorkingSetSize),
                        private_commit_bytes=int(c.PrivateUsage),
                        peak_private_commit_bytes=int(c.PeakPagefileUsage))
        resident = None
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                resident = int(line.split()[1]) * 1024
                break
        if resident is None:
            raise RuntimeError('无法读取 /proc/self/status 的 VmRSS')
        return dict(resident_bytes=resident,
                    peak_resident_bytes=int(self.resource.getrusage(self.resource.RUSAGE_SELF).ru_maxrss) * 1024,
                    private_commit_bytes=None, peak_private_commit_bytes=None)


def input_fingerprints(inputs):
    """用有限大小缓冲散列输入；不为了验证而复制整个输入数组。"""
    q, k, v, kwargs = inputs
    arrays = [q, k, v] + ([] if kwargs['attn_mask'] is None else [kwargs['attn_mask']])
    results = []
    for array in arrays:
        digest = hashlib.sha256()
        with np.nditer(array, flags=['external_loop', 'buffered', 'zerosize_ok'],
                       op_flags=['readonly'], order='C', buffersize=8192) as iterator:
            for chunk in iterator:
                digest.update(chunk.tobytes())
        results.append(dict(shape=list(array.shape), strides=list(array.strides),
                            dtype=array.dtype.str, writeable=bool(array.flags.writeable),
                            sha256=digest.hexdigest()))
    return results


def memory_worker(request_path):
    """内部子进程入口。峰值在参考计算、输出核验和 JSON 写入之前读取。"""
    global np
    request = json.loads(request_path.read_text(encoding='utf-8'))
    output_path = Path(request['result_path'])
    response = dict(status='running', pid=os.getpid(), seed=request['seed'],
                    worker_started_at=datetime.now().astimezone().isoformat(),
                    hostname=platform.node(), protocol='fresh_process_single_cold_call_v1')
    limiter = None
    try:
        for variable in THREAD_VARS:
            os.environ[variable] = str(request['threads'])
        import numpy as np
        function, metadata = load_implementation(Path(request['path']), request['function'], 'memory')
        if metadata['sha256'] != request['sha256']:
            raise ValidationError('内存子进程中的代码版本与父进程记录不一致')
        threadpool_info = None
        try:
            from threadpoolctl import threadpool_info, threadpool_limits
            limiter = threadpool_limits(limits=request['threads'])
        except ImportError:
            pass
        reader = NativeMemoryReader()
        response['available_cpu_ids'] = reader.affinity()
        expected_affinity = request.get('expected_available_cpu_ids')
        if (expected_affinity is not None and response['available_cpu_ids'] is not None and
                expected_affinity != response['available_cpu_ids']):
            raise ValidationError('内存子进程的可用 CPU 与父进程声明不一致')
        # 导入、原生计数器初始化、输入生成、输入散列均在测量之前完成。
        inputs = make_inputs(request['case'], request['seed'])
        q, k, v, kwargs = inputs
        original_fingerprints = input_fingerprints(inputs)
        response.update(method=reader.method, implementation=metadata,
                        input=input_metadata(*inputs), numpy=np.__version__,
                        requested_threads=request['threads'],
                        logical_input_bytes=sum(a.nbytes for a in (q, k, v)) +
                            (0 if kwargs['attn_mask'] is None else kwargs['attn_mask'].nbytes))
        gc.collect()
        before = reader.read()
        actual = function(q, k, v, **kwargs)
        after = reader.read()  # 输出保持存活；先读计数器，后进行任何验证。
        response.update(before_call=before, immediately_after_call=after,
                        new_resident_highwater=after['peak_resident_bytes'] > before['peak_resident_bytes'],
                        new_private_commit_highwater=(None if after['peak_private_commit_bytes'] is None else
                            after['peak_private_commit_bytes'] > before['peak_private_commit_bytes']))
        # 同时记录前后高水位，不能将启动/输入准备的峰值冒充算子峰值。
        if input_fingerprints(inputs) != original_fingerprints:
            raise ValidationError('内存测量期间实现修改了输入或掩码')
        fresh_inputs = make_inputs(request['case'], request['seed'])
        expected, masked = reference_sdpa(*fresh_inputs[:3], **fresh_inputs[3])
        response['correctness'] = check_output(actual, expected, masked, saved=[])
        if threadpool_info is not None:
            response['threadpools'] = threadpool_info()
            if any(pool.get('num_threads', 0) > request['threads'] for pool in response['threadpools']):
                raise ValidationError('内存子进程的实际后端线程数超过声明限制')
        if reader.affinity() != response['available_cpu_ids']:
            raise ValidationError('内存测量期间实现改变了 CPU 亲和性')
        response['status'] = 'passed'
        code = 0
    except Exception as exc:
        response['status'] = 'failed'
        response['error'] = error_record(exc)
        code = 1
    finally:
        if limiter is not None:
            limiter.restore_original_limits()
        save_report(output_path, response)
    return code


def summarize_memory(records):
    """汇总独立新进程的绝对数值；不计算“峰值减起始”的伪算子开销。"""
    def statistics_for(stage, key):
        values = [r[stage][key] for r in records if r[stage][key] is not None]
        return None if not values else dict(median_bytes=float(np.median(values)),
                                           min_bytes=min(values), max_bytes=max(values))
    return dict(repetitions=len(records),
                start_resident=statistics_for('before_call', 'resident_bytes'),
                start_private_commit=statistics_for('before_call', 'private_commit_bytes'),
                pre_call_resident_highwater=statistics_for('before_call', 'peak_resident_bytes'),
                resident_highwater_until_return=statistics_for('immediately_after_call', 'peak_resident_bytes'),
                pre_call_private_commit_highwater=statistics_for('before_call', 'peak_private_commit_bytes'),
                private_commit_highwater_until_return=statistics_for('immediately_after_call', 'peak_private_commit_bytes'),
                new_resident_highwater_count=sum(r['new_resident_highwater'] for r in records),
                new_private_commit_highwater_count=(None if records[0]['new_private_commit_highwater'] is None else
                    sum(r['new_private_commit_highwater'] for r in records)))


def run_memory_suite(args, report, ui, specs):
    """所有计时完成后，串行创建新进程，不用主评测进程的峰值做对比。"""
    ui.section('3. 独立内存测量  |  新进程、冷调用、系统高水位')
    ui.line(f'  每个实现/用例测 {args.memory_repeat} 个新进程；不预热，不定时采样。')
    directory = tempfile.TemporaryDirectory(prefix='ncuscc_memory_')
    folder = Path(directory.name).resolve()
    if folder.parent != Path(tempfile.gettempdir()).resolve() or not folder.name.startswith('ncuscc_memory_'):
        raise RuntimeError('内存测量临时目录边界校验失败')
    try:
        for index, spec in enumerate(specs):
            entry = dict(case=spec, seeds=[], worker_order=[], results={}, passed=False)
            report['memory'].append(entry)
            for label in report['implementations']:
                entry['results'][label] = dict(records=[])
            for repetition in range(args.memory_repeat):
                seed = case_seed(args.seed, 'memory', spec['name'], repetition)
                entry['seeds'].append(seed)
                order = list(report['implementations'])
                if (index + repetition) % 2:
                    order.reverse()
                entry['worker_order'].append(order)
                for label in order:
                    ui.progress(f'内存用例 {index + 1}/{len(specs)}', repetition, args.memory_repeat)
                    report['active_check'] = dict(case=spec['name'], implementation=label,
                                                phase='memory', repetition=repetition + 1, seed=seed)
                    metadata = report['implementations'][label]
                    request_path = folder / 'request.json'
                    result_path = folder / 'response.json'
                    if result_path.exists():
                        result_path.unlink()
                    request = dict(case=spec, seed=seed, threads=args.threads,
                                   path=metadata['path'], function=metadata['function'],
                                   sha256=metadata['sha256'], result_path=str(result_path),
                                   expected_available_cpu_ids=report.get('environment', {}).get('available_cpu_ids'))
                    request_path.write_text(json.dumps(json_ready(request), ensure_ascii=False), encoding='utf-8')
                    command = [sys.executable, str(Path(__file__).resolve()), '--_memory-worker', str(request_path)]
                    environment = os.environ.copy()
                    environment['PYTHONIOENCODING'] = 'utf-8'
                    try:
                        completed = subprocess.run(command, capture_output=True, text=True,
                                                   encoding='utf-8', errors='replace',
                                                   env=environment, timeout=args.memory_timeout,
                                                   creationflags=(subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0))
                    except subprocess.TimeoutExpired as exc:
                        entry['results'][label]['worker_failure'] = dict(type='TimeoutExpired',
                            timeout_seconds=args.memory_timeout, message='内存子进程超时，已终止')
                        raise ValidationError(f'内存子进程超过 {args.memory_timeout:g} 秒') from exc
                    if not result_path.exists():
                        entry['results'][label]['worker_failure'] = dict(returncode=completed.returncode,
                            stdout=completed.stdout, stderr=completed.stderr)
                        raise ValidationError('内存子进程未返回结果', {'returncode': completed.returncode})
                    result = json.loads(result_path.read_text(encoding='utf-8'))
                    result['returncode'] = completed.returncode
                    if completed.stdout.strip():
                        result['worker_stdout'] = completed.stdout
                    if completed.stderr.strip():
                        result['worker_stderr'] = completed.stderr
                    entry['results'][label]['records'].append(result)
                    if completed.returncode or result['status'] != 'passed':
                        raise ValidationError('内存子进程的计算或测量未通过', result.get('error', {}))
            for result in entry['results'].values():
                result['summary'] = summarize_memory(result['records'])
            entry['passed'] = True
            ui.clear_progress()
        ui.memory_results(report['memory'])
    finally:
        directory.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--implementation', type=Path,
                        default=Path(__file__).resolve().parent / 'baseline.py',
                        help='待测 Python 文件，默认同目录 baseline.py')
    parser.add_argument('--baseline', type=Path, help='可选对照文件；指定后进行同进程成对测量')
    parser.add_argument('--function', default='sdpa', help='待测函数名，默认 sdpa')
    parser.add_argument('--baseline-function', default='sdpa', help='对照函数名，默认 sdpa')
    parser.add_argument('--quick', action='store_true', help='跳过 512 和 1024 性能用例')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true', help='仅检查正确性，不测量耗时或内存')
    modes.add_argument('--memory-only', action='store_true', help='正确性通过后仅测独立进程内存，不计时')
    parser.add_argument('--skip-memory', action='store_true', help='跳过独立进程内存测量')
    parser.add_argument('--memory-repeat', type=int, default=3,
                        help='每个用例、每种实现的新进程内存测量次数，默认 3，至少 1')
    parser.add_argument('--memory-timeout', type=float, default=120,
                        help='单个内存子进程的超时秒数，默认 120')
    parser.add_argument('--no-progress', action='store_true', help='关闭终端动态进度')
    parser.add_argument('--threads', type=int, default=1, help='请求的线程数，默认 1')
    parser.add_argument('--warmup', type=int, default=5, help='每用例预热次数，默认 5，至少 2')
    parser.add_argument('--repeat', type=int, default=20,
                        help='默认 20，至少 5；成对模式奇数次数自动补 1，以平衡执行顺序')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, help='JSON 路径，默认写入脚本旁 results 文件夹')
    parser.add_argument('--html-output', type=Path, help='可视化 HTML 报告路径，默认与 JSON 同名同目录')
    parser.add_argument('--no-html', action='store_true', help='不生成可视化 HTML 报告')
    parser.add_argument('--render-html', type=Path, metavar='JSON_PATH',
                        help='直接将已有评测 JSON 渲染为交互式 HTML 可视化报告后退出')
    parser.add_argument('--power-mode', default='未声明', help='填写实际电源模式')
    parser.add_argument('--power-source', default='未声明', help='填写 ac 或 battery 等实际情况')
    parser.add_argument('--environment', default='未声明', help='填写 native / wsl / container / vm')
    parser.add_argument('--device-label', default=platform.node(), help='本机设备标签')
    parser.add_argument('--cpu-allocation', default=None, help='虚拟机、容器或 WSL 的 CPU 分配')
    parser.add_argument('--memory-allocation', default=None, help='虚拟机、容器或 WSL 的内存分配')
    parser.add_argument('--intermediate-precision', default='未声明',
                        help='待测实现的中间精度说明，例如 float64 或混合精度；由作者据实填写')
    args = parser.parse_args()
    if args.render_html is not None:
        src = args.render_html.resolve(strict=True)
        loaded = json.loads(src.read_text(encoding='utf-8'))
        dst = args.html_output or src.with_suffix('.html')
        save_html_report(dst, loaded)
        print(f'已生成可视化报告：{dst.resolve()}')
        return 0
    if args.threads < 1 or args.warmup < 2 or args.repeat < 5 or args.seed < 0:
        parser.error('线程数至少 1，预热至少 2 次，测量至少 5 次，随机种子非负')
    if args.memory_repeat < 1 or not math.isfinite(args.memory_timeout) or args.memory_timeout <= 0:
        parser.error('内存测量次数至少 1，内存子进程超时必须是有限正数')
    if args.memory_only and args.skip_memory:
        parser.error('--memory-only 与 --skip-memory 不能同时使用')
    args.requested_repeat = args.repeat
    if args.baseline and args.repeat % 2:
        args.repeat += 1
    for variable in THREAD_VARS:
        os.environ[variable] = str(args.threads)
    global np
    try:
        import numpy as np
    except ImportError:
        parser.exit(1, '请先安装 NumPy：python -m pip install numpy\n')
    now = datetime.now().astimezone()
    output = args.output or Path(__file__).resolve().parent / 'results' / (
        f'evaluation_{now:%Y%m%d_%H%M%S_%f}.json')
    protected = {Path(__file__).resolve(), args.implementation.resolve()}
    if args.baseline:
        protected.add(args.baseline.resolve())
    if output.resolve() in protected or output.suffix.lower() != '.json':
        parser.error('--output 必须是 JSON 文件路径，且不能覆盖评测脚本或待测实现')
    html_output = None if args.no_html else (args.html_output or output.with_suffix('.html'))
    if html_output is not None and (html_output.resolve() in protected or html_output.suffix.lower() != '.html'):
        parser.error('--html-output 必须是 HTML 文件路径，且不能覆盖评测脚本或待测实现')
    report = dict(schema_version=5, status='running', timestamp=now.isoformat(),
                  mode='paired' if args.baseline else 'single', implementations={},
                  comparison_valid=False, command=[sys.executable, *sys.argv], cwd=str(Path.cwd()),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment={}, notes=[],
                  settings=dict(seed=args.seed, warmup=args.warmup, repeat=args.repeat,
                                requested_repeat=args.requested_repeat, check_only=args.check_only,
                                memory_only=args.memory_only,
                                memory_enabled=not args.skip_memory and not args.check_only,
                                memory_repeat=args.memory_repeat, memory_timeout=args.memory_timeout,
                                quick=args.quick, dtype='float32',
                                input_distribution='uniform(-1,1)，正确性边界用例另设',
                                seed_scheme='sha256(base_seed:phase:case_name:repetition) 的前 8 字节，小端整数',
                                tolerance='abs(actual-reference) <= 1e-4 + 1e-3*abs(reference)',
                                timer='time.perf_counter_ns',
                                cache_policy='每组成对调用共享同一份新输入；执行顺序严格交替；不人为清空缓存',
                                performance_reporting='中位耗时、最小/最大耗时和逐次原始记录；加速比为两种实现的中位耗时之比，无额外性能判定阈值',
                                timing_scope='完整 sdpa 调用；排除输入生成、参考计算、检查及文件写入'),
                  correctness=[], correctness_failures=[], performance=[], memory=[],
                  memory_measurement_valid=False,
                  memory_protocol=dict(name='fresh_process_single_cold_call_v1',
                      unit='bytes；终端按 MiB=1024**2 bytes 显示',
                      scope='每次新进程；导入、输入生成、有限缓冲输入散列完成后读准备计数器；'
                            '不预热，调用一次算子，输出保持存活，立即读计数器；之后才重新生成参考输入并核验',
                      peak_semantics='操作系统进程累计高水位，包含启动/准备、解释器、库、输入、输出、BLAS工作区；'
                                     '不包含读数之后的参考计算。不是临时数组精确字节数。'
                                     '仅统计本进程及其线程，不合并被测实现自行启动的子进程。',
                      limitations='不重置累计峰值；通过准备/结束两组高水位和新增峰次数判断是否被准备阶段覆盖；'
                                  '不以运行前后内存差估算峰值；不跨操作系统/工具直接比较。',
                      windows_api='GetProcessMemoryInfo: PeakWorkingSetSize / WorkingSetSize / '
                                  'PeakPagefileUsage（峰值私有提交量）/ PrivateUsage',
                      linux_api='getrusage(RUSAGE_SELF).ru_maxrss（KiB 转 bytes）；/proc/self/status VmRSS',
                      documentation=['https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex',
                                     'https://man7.org/linux/man-pages/man2/getrusage.2.html']))
    ui = TerminalUI(bool(args.baseline), progress=not args.no_progress)
    exit_code = 0
    limiter = None
    threadpool_info = None
    performance_started = False
    try:
        implementations = {}
        if args.baseline:
            function, metadata = load_implementation(args.baseline, args.baseline_function, 'baseline')
            implementations['baseline'] = function
            report['implementations']['baseline'] = metadata
        function, metadata = load_implementation(args.implementation, args.function, 'target')
        implementations['target'] = function
        report['implementations']['target'] = metadata
        report['same_source_control'] = bool(args.baseline and args.baseline_function == args.function and
            (report['implementations']['baseline']['sha256'] == metadata['sha256'] or
             report['implementations']['baseline']['module_ast_sha256'] == metadata['module_ast_sha256']))
        # 环境变量在 NumPy 导入之前设置；可选 threadpoolctl 同时核实并约束已加载后端。
        try:
            from threadpoolctl import threadpool_info, threadpool_limits
            limiter = threadpool_limits(limits=args.threads)
            report['thread_control'] = '环境变量 + threadpoolctl（当前环境已安装）'
        except ImportError:
            report['thread_control'] = '导入前环境变量；threadpoolctl 未安装'
            report['notes'].append('后端线程数未能结构化核实；环境变量是线程请求，不是 CPU 绑核。')
        report['environment'] = environment_info(args)
        if threadpool_info is not None:
            report['environment']['threadpools'] = threadpool_info()
        report['notes'].append('后台负载、温度和 CPU 频率无法由本脚本保持恒定；请结合原始记录复测。')
        if args.environment == '未声明' or args.power_mode == '未声明' or args.power_source == '未声明':
            report['notes'].append('正式报告请据实补充 --environment、--power-mode 和 --power-source。')
        if str(args.environment).lower() in ('vm', 'container', 'wsl') and (
                not args.cpu_allocation or not args.memory_allocation):
            report['notes'].append('在 VM/容器/WSL 环境下，正式报告请补充 --cpu-allocation 与 --memory-allocation。')
        ui.header(args, report['environment'])
        ui.section('1. 正确性检查  |  独立 float64 参考')
        specs = correctness_cases()
        report['test_manifest'] = dict(correctness=specs,
                                      performance=[] if args.check_only or args.memory_only else performance_cases(args.quick),
                                      memory=[] if args.check_only or args.skip_memory else performance_cases(args.quick))
        for idx, spec in enumerate(specs):
            seed = case_seed(args.seed, 'correctness', spec['name'])
            record = dict(case=spec, seed=seed, results={}, passed=False)
            report['correctness'].append(record)
            for label, function in implementations.items():
                report['active_check'] = dict(case=spec['name'], implementation=label)
                try:
                    # 正确性阶段独立重建输入，防止错误实现影响其他实现的诊断。
                    inputs = make_inputs(spec, seed)
                    q, k, v, kwargs = inputs
                    expected, masked = reference_sdpa(q, k, v, **kwargs)
                    saved = snapshots(q, k, v, kwargs)
                    _, metrics = run_call(function, inputs, expected, masked, saved, measured=False)
                    record['input'] = input_metadata(*inputs)
                    record['results'][label] = dict(passed=True, **metrics)
                except Exception as exc:
                    failure = error_record(exc)
                    record['results'][label] = dict(passed=False, error=failure)
                    report['correctness_failures'].append(dict(case=spec['name'],
                        implementation=label, seed=seed, **failure))
            record['passed'] = all(result['passed'] for result in record['results'].values())
            ui.progress('检查中', idx + 1, len(specs))
        if report['correctness_failures']:
            first = report['correctness_failures'][0]
            report['active_check'] = dict(case=first['case'], implementation=first['implementation'])
            raise ValidationError(f"{len(report['correctness_failures'])} 项正确性检查失败，未开始计时")
        ui.line(f'  通过：{len(specs)}/{len(specs)} 组'
                '  |  数值误差、类型、全屏蔽行、输入完整性均符合要求')
        perf_specs = [] if args.check_only else performance_cases(args.quick)
        timing_specs = [] if args.memory_only else perf_specs
        if timing_specs:
            ui.performance_header()
            performance_started = True
        for idx, spec in enumerate(timing_specs):
            entry = dict(case=spec, warmup_seeds=[], measured_seeds=[], execution_order=[],
                         results={label: dict(raw_ns=[], raw_ms=[], measured_checks=[])
                                  for label in implementations}, passed=False, comparison_valid=False)
            report['performance'].append(entry)
            for repetition in range(args.warmup + args.repeat):
                ui.progress(f'用例 {idx + 1}/{len(perf_specs)}', repetition,
                            args.warmup + args.repeat)
                measured = repetition >= args.warmup
                round_index = repetition - args.warmup if measured else repetition
                phase = 'measured' if measured else 'warmup'
                seed = case_seed(args.seed, phase, spec['name'], round_index)
                order = list(implementations)
                if (round_index + idx) % 2:
                    order.reverse()
                entry['measured_seeds' if measured else 'warmup_seeds'].append(seed)
                if measured:
                    entry['execution_order'].append(order)
                # 每对共享完全相同的数组与布局，不固定生成/复制“更热”的待测输入。
                inputs = make_inputs(spec, seed)
                q, k, v, kwargs = inputs
                expected, masked = reference_sdpa(q, k, v, **kwargs)
                saved = snapshots(*inputs)
                if repetition == 0:
                    entry['input'] = input_metadata(*inputs)
                for label in order:
                    report['active_check'] = dict(case=spec['name'], implementation=label,
                                                phase=phase, repetition=round_index + 1, seed=seed)
                    # 每次立即在计时外核验输入，防止修改输入的实现污染第二个调用。
                    elapsed, metrics = run_call(implementations[label], inputs, expected,
                                                masked, saved, measured)
                    if measured:
                        entry['results'][label]['raw_ns'].append(elapsed)
                        entry['results'][label]['raw_ms'].append(elapsed / 1_000_000)
                        entry['results'][label]['measured_checks'].append(metrics)
            for label, result in entry['results'].items():
                result.update(timing_statistics(result['raw_ns']))
            if args.baseline:
                compare_timings(entry)
            entry['passed'] = True
            ui.performance_row(entry, idx + 1)
        if performance_started:
            ui.table_border()
            ui.timing_ranges(report['performance'])
            performance_started = False
        if not args.skip_memory and perf_specs:
            run_memory_suite(args, report, ui, perf_specs)
            report['memory_measurement_valid'] = True
        # 保存的文件版本必须与实际加载的版本对应，防止运行中编辑产生歧义。
        for label, metadata in report['implementations'].items():
            if hashlib.sha256(Path(metadata['path']).read_bytes()).hexdigest() != metadata['sha256']:
                report['active_check'] = dict(case='source_integrity', implementation=label)
                raise ValidationError('运行期间实现文件发生变化，本轮结果不作为有效对比')
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != report['script_sha256']:
            raise ValidationError('运行期间评测脚本发生变化，本轮结果不作为有效对比')
        report['environment']['thread_environment_end'] = {k: os.environ.get(k) for k in THREAD_VARS}
        if report['environment']['thread_environment_end'] != report['environment']['thread_environment']:
            raise ValidationError('实现改变了全局线程环境变量，本轮结果不作为有效对比')
        if threadpool_info is not None:
            report['environment']['threadpools_end'] = threadpool_info()
            if any(pool.get('num_threads', 0) > args.threads
                   for pool in report['environment']['threadpools_end']):
                raise ValidationError('实际后端线程数超过本轮声明的限制')
        report.pop('active_check', None)
        report['status'] = 'passed'
        report['comparison_valid'] = bool(args.baseline and timing_specs)
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = error_record(exc)
        ui.clear_progress()
        if performance_started:
            ui.table_border()
        exit_code = 1
    except KeyboardInterrupt as exc:
        report['status'] = 'interrupted'
        report['error'] = dict(type='KeyboardInterrupt', message='用户中断，已保存完成的原始记录')
        ui.clear_progress()
        exit_code = 130
    finally:
        if report['status'] != 'passed':
            report['memory_measurement_valid'] = False
            for entry in report['performance']:
                entry['comparison_valid'] = False
                entry.pop('speedup', None)
        if limiter is not None:
            limiter.restore_original_limits()
        report['finished_at'] = datetime.now().astimezone().isoformat()
        report['summary'] = build_summary(report)
        save_report(output, report)
        if html_output is not None:
            save_html_report(html_output, report)
        ui.finish(report, output, html_output=html_output)
    return exit_code


if __name__ == '__main__':
    if sys.argv[1:2] == ['--_memory-worker']:
        if len(sys.argv) != 3:
            raise SystemExit('内部内存子进程参数无效')
        raise SystemExit(memory_worker(Path(sys.argv[2])))
    raise SystemExit(main())
