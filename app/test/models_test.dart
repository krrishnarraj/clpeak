import 'package:xpupeak/src/ffi/xpupeak_events.dart';
import 'package:xpupeak/src/model/catalog.dart';
import 'package:xpupeak/src/model/device_info.dart';
import 'package:xpupeak/src/model/device_text.dart';
import 'package:xpupeak/src/model/result_model.dart';
import 'package:xpupeak/src/model/run_config.dart';
import 'package:xpupeak/src/model/run_document.dart';
import 'package:xpupeak/src/model/run_summary.dart';
import 'package:flutter_test/flutter_test.dart';

BackendCatalog _catalog() => BackendCatalog.fromJson({
      'backends': [
        {
          'name': 'Metal',
          'flag': 'metal',
          'available': true,
          'devices': [
            {
              'backend': 'Metal',
              'name': 'Apple M1 Pro',
              'type': 'gpu',
              'device_index': 0,
            },
          ]
        },
        {
          'name': 'OpenCL',
          'flag': 'opencl',
          'available': true,
          'devices': [
            {
              'backend': 'OpenCL',
              'platform': 'Apple',
              'name': 'M1 Pro CPU',
              'type': 'cpu',
              'platform_index': 0,
              'device_index': 0,
            },
            {
              'backend': 'OpenCL',
              'platform': 'Apple',
              'name': 'M1 Pro GPU',
              'type': 'gpu',
              'platform_index': 0,
              'device_index': 1,
            },
          ]
        },
        {
          'name': 'CPU',
          'flag': 'cpu',
          'available': true,
          'devices': [
            {
              'backend': 'CPU',
              'name': 'Apple M1 Pro',
              'type': 'cpu',
              'device_index': 0,
            },
          ]
        },
        {
          'name': 'ONNX',
          'flag': 'onnx',
          'available': true,
          'devices': [
            {
              'backend': 'ONNX',
              'name': 'CPUExecutionProvider',
              'type': 'cpu',
              'device_index': 0,
              'software': {
                'version': '1.20.1',
                'provider': 'CPUExecutionProvider',
              },
            },
            {
              'backend': 'ONNX',
              'name': 'CoreMLExecutionProvider',
              'type': 'npu',
              'device_index': 1,
              'software': {
                'version': '1.20.1',
                'provider': 'CoreMLExecutionProvider',
              },
            },
          ]
        },
        {'name': 'Vulkan', 'flag': 'vulkan', 'available': false, 'devices': []},
      ]
    });

void main() {
  group('RunConfig.toArgs', () {
    test('full selection emits no flags', () {
      final catalog = _catalog();
      final config = RunConfig.allDevices(catalog);
      expect(config.toArgs(catalog), isEmpty);
    });

    test('a deselected backend leaves the explicit list of everything else',
        () {
      final catalog = _catalog();
      final config = RunConfig.allDevices(catalog);
      config.selectedDevices.remove('Metal');
      expect(config.toArgs(catalog),
          ['--devices', 'opencl:0,opencl:1,cpu:0,onnx:0,onnx:1']);
    });

    test('a partial selection names every selected device as flag:index', () {
      final catalog = _catalog();
      final config = RunConfig.allDevices(catalog);
      config.toggleDevice(
          'OpenCL', (platformIndex: 0, deviceIndex: 0), false);
      config.toggleDevice('ONNX', (platformIndex: 0, deviceIndex: 1), false);
      expect(config.toArgs(catalog),
          ['--devices', 'metal:0,opencl:1,cpu:0,onnx:0']);
    });

    test('the flag comes from the catalog, not the display name', () {
      final catalog = BackendCatalog.fromJson({
        'backends': [
          {
            'name': 'Core ML',
            'flag': 'coreml',
            'available': true,
            'devices': [
              {
                'backend': 'Core ML',
                'name': 'Apple Neural Engine',
                'type': 'npu',
                'device_index': 0,
              },
              {
                'backend': 'Core ML',
                'name': 'CPU',
                'type': 'cpu',
                'device_index': 1,
              },
            ]
          },
        ]
      });
      final config = RunConfig.allDevices(catalog);
      config.toggleDevice('Core ML', (platformIndex: 0, deviceIndex: 1), false);
      expect(config.toArgs(catalog), ['--devices', 'coreml:0']);
    });

    test('nothing selected runs nothing', () {
      final catalog = _catalog();
      final config = RunConfig.allDevices(catalog);
      config.selectedDevices.clear();
      expect(config.toArgs(catalog),
          ['--no-metal', '--no-opencl', '--no-cpu', '--no-onnx']);
    });

    test('category subset flips to allow-list flags', () {
      final catalog = _catalog();
      final config = RunConfig.allDevices(catalog);
      config.categories
        ..clear()
        ..addAll({BenchCategory.compute, BenchCategory.bandwidth});
      final args = config.toArgs(catalog);
      expect(args, containsAll(['--compute', '--bandwidth']));
      expect(args, isNot(contains('--latency')));
    });

    test('non-default budgets emit time flags', () {
      final catalog = _catalog();
      final config = RunConfig.allDevices(catalog,
          maxTimeMs: 200, maxTimeMlGpuMs: 400, maxTimeCpuMs: 500);
      final args = config.toArgs(catalog);
      expect(args, containsAllInOrder(['--max-time-gpu', '200']));
      expect(args, containsAllInOrder(['--max-time-ml-gpu', '400']));
      expect(args, containsAllInOrder(['--max-time-cpu', '500']));
    });

    test('defaults emit no time flags', () {
      final catalog = _catalog();
      final config = RunConfig.allDevices(catalog);
      expect(config.toArgs(catalog).where((a) => a.startsWith('--max-time')),
          isEmpty);
    });
  });

  group('event decoding', () {
    Map<String, dynamic> testHeader({
      String test = 'single-precision-compute',
      String title = 'Single-precision compute',
      String category = 'compute',
      String shape = 'homogeneous',
      String unit = 'FLOPS',
      String quantity = 'flops',
      String direction = 'higher_is_better',
      String variant = '',
      String axis = '',
      String desc = '',
    }) =>
        {
          'test': test,
          'title': title,
          'variant': variant,
          'axis': axis,
          'category': category,
          'shape': shape,
          'direction': direction,
          'quantity': quantity,
          'unit': unit,
          'desc': desc,
        };

    test('test_begin carries the resolved header', () {
      final e = XpuPeakEvent.fromJson({
        't': 'test_begin',
        'backend': 'CPU',
        'platform': 'CPU',
        'device': 'M1',
        'driver': '',
        ...testHeader(
          test: 'memory-latency',
          title: 'Memory latency',
          category: 'latency',
          shape: 'heterogeneous',
          unit: 's',
          quantity: 'seconds',
          direction: 'lower_is_better',
          axis: 'cache level',
          desc: 'How long the core waits for one memory read.',
        ),
        'reopened': false,
      });
      final h = (e as TestBeginEvent).header;
      expect(h.id, 'memory-latency');
      expect(h.title, 'Memory latency');
      expect(h.shape, TestShape.heterogeneous);
      expect(h.direction, Direction.lowerIsBetter);
      expect(h.axis, 'cache level');
      expect(h.units.quantity, Quantity.seconds);
      expect(h.description, 'How long the core waits for one memory read.');
    });

    test('an undocumented test decodes with empty documentation', () {
      final e = XpuPeakEvent.fromJson({
        't': 'test_begin',
        'backend': 'CPU',
        'device': 'M1',
        ...testHeader(test: 'atomics', title: 'Atomic latency'),
      });
      expect((e as TestBeginEvent).header.description, isEmpty);
    });

    test('metric event carries the reading and its note', () {
      final e = XpuPeakEvent.fromJson({
        't': 'metric',
        'backend': 'CPU',
        'platform': 'CPU',
        'device': 'M1',
        'driver': '',
        'test': 'memory-latency',
        'variant': '',
        'metric': 'DRAM x8',
        'label': '',
        'value': 16.15,
        'minfo': 'Eight independent chases at once.',
      });
      final m = e as MetricEvent;
      expect(m.testKey, 'memory-latency');
      expect(m.metric.value, 16.15);
      expect(m.metric.status, ResultStatus.ok);
      expect(m.metric.description, 'Eight independent chases at once.');
    });

    test('a reading with a variant keys off id@variant', () {
      final e = XpuPeakEvent.fromJson({
        't': 'metric',
        'backend': 'CPU',
        'test': 'single-precision-compute',
        'variant': 'AVX2+FMA',
        'metric': 'MT',
        'value': 900.0,
      });
      expect((e as MetricEvent).testKey, 'single-precision-compute@AVX2+FMA');
    });

    test('a reading that overrides its unit keeps its own', () {
      final e = XpuPeakEvent.fromJson({
        't': 'metric',
        'backend': 'CUDA',
        'test': 'gemm',
        'metric': 'int8',
        'value': 74.2,
        'unit': 'TOPS',
        'quantity': 'ops',
      });
      final m = (e as MetricEvent).metric;
      expect(m.units, isNotNull);
      expect(m.units!.symbol, 'TOPS');
      expect(m.units!.quantity, Quantity.ops);
    });

    test('a failed reading carries status and reason, not a value', () {
      final e = XpuPeakEvent.fromJson({
        't': 'metric',
        'backend': 'Metal',
        'test': 'gemm',
        'metric': 'bf16',
        'status': 'unsupported',
        'reason': 'requires M3+',
      });
      final m = (e as MetricEvent).metric;
      expect(m.status, ResultStatus.unsupported);
      expect(m.isOk, isFalse);
      expect(m.reason, 'requires M3+');
    });

    test('done event', () {
      final e = XpuPeakEvent.fromJson(
          {'t': 'done', 'status': -2, 'cancelled': true});
      expect(e, isA<DoneEvent>());
      expect((e as DoneEvent).cancelled, isTrue);
    });

    test('test_skipped names every reading it stands in for', () {
      final e = XpuPeakEvent.fromJson({
        't': 'test_skipped',
        'backend': 'Metal',
        'platform': 'Metal',
        'device': 'M1',
        'driver': 'macOS',
        ...testHeader(
            test: 'matrix-compute',
            title: 'Matrix engine',
            unit: 'FLOPS'),
        'metrics': ['fp16', 'bf16'],
        'status': 'unsupported',
        'reason': 'requires M3+',
      });
      final s = e as TestSkippedEvent;
      final metrics = s.toMetrics();
      expect(metrics.map((m) => m.id), ['fp16', 'bf16']);
      expect(metrics.every((m) => m.status == ResultStatus.unsupported), isTrue);
      expect(metrics.first.reason, 'requires M3+');
    });
  });

  group('RunDocument', () {
    TestHeader header({
      String id = 'single-precision-compute',
      String title = 'Single-precision compute',
      BenchCategory category = BenchCategory.compute,
      TestShape shape = TestShape.homogeneous,
      Direction direction = Direction.higherIsBetter,
      String variant = '',
      String axis = '',
      String description = '',
      Units units = const Units(
          symbol: 'FLOPS', quantity: Quantity.flops),
    }) =>
        TestHeader(
          id: id,
          title: title,
          category: category,
          shape: shape,
          direction: direction,
          variant: variant,
          axis: axis,
          description: description,
          units: units,
        );

    const nsUnits =
        Units(symbol: 's', quantity: Quantity.seconds);

    test('groups by run, category, test', () {
      final doc = RunDocument();
      final metal = doc.runFor('Metal', 'Metal', 'M1');
      metal.openTest(header())
        ..metrics.add(const MetricResult(id: 'x1', value: 100))
        ..metrics.add(const MetricResult(id: 'x2', value: 120));
      metal
          .openTest(header(
              id: 'global-memory-bandwidth',
              title: 'Global memory bandwidth',
              category: BenchCategory.bandwidth,
              units: const Units(
                  symbol: 'B/s',
                  quantity: Quantity.bytesPerSecond)))
          .metrics
          .add(const MetricResult(id: 'x1', value: 200));
      doc
          .runFor('CPU', 'CPU', 'M1')
          .openTest(header())
          .metrics
          .add(const MetricResult(id: 'float', value: 50));

      expect(doc.runs, hasLength(2));
      final run = doc.runs.first;
      expect(run.categories, hasLength(2));
      final fp = run.categories.first;
      expect(fp.category, BenchCategory.compute);
      expect(fp.tests.single.metrics, hasLength(2));
      expect(fp.tests.single.peakMetric!.value, 120);
    });

    test('a reopened test appends rather than duplicating', () {
      final doc = RunDocument();
      final run = doc.runFor('CUDA', 'CUDA', 'RTX');
      run
          .openTest(header(id: 'gemm', title: 'Matrix multiply'))
          .metrics
          .add(const MetricResult(id: 'fp32', value: 14.87));
      // The int phase reopens the same test with the same header.
      run
          .openTest(header(id: 'gemm', title: 'Matrix multiply'))
          .metrics
          .add(const MetricResult(id: 'int8', value: 74.2));

      expect(run.categories.single.tests, hasLength(1));
      expect(run.categories.single.tests.single.metrics, hasLength(2));
    });

    test('variants of one test are separate rows', () {
      final doc = RunDocument();
      final run = doc.runFor('CPU', 'CPU', 'M1');
      run.openTest(header(variant: 'SSE2'));
      run.openTest(header(variant: 'AVX2+FMA'));
      expect(run.categories.single.tests, hasLength(2));
      expect(run.categories.single.tests.map((t) => t.key), [
        'single-precision-compute@SSE2',
        'single-precision-compute@AVX2+FMA',
      ]);
      expect(run.categories.single.tests.first.displayTitle,
          contains('SSE2'));
    });

    test('a heterogeneous test never collapses', () {
      final doc = RunDocument();
      final t = doc.runFor('CUDA', 'CUDA', 'RTX').openTest(header(
          id: 'gemm',
          title: 'Matrix multiply',
          shape: TestShape.heterogeneous,
          axis: 'data type'));
      t.metrics.addAll(const [
        MetricResult(id: 'fp32', value: 14.87),
        MetricResult(id: 'nvfp4', value: 300.43),
      ]);
      expect(t.collapsible, isFalse);
    });

    test('a single-reading test collapses whatever its shape', () {
      final doc = RunDocument();
      final t = doc.runFor('Metal', 'Metal', 'M1').openTest(header(
          id: 'attention',
          title: 'Attention',
          shape: TestShape.heterogeneous));
      t.metrics.add(const MetricResult(id: 'fp16', value: 2.9));
      expect(t.collapsible, isTrue);
      expect(t.peakMetric!.value, 2.9);
    });

    test('documentation rides the header and the readings', () {
      final doc = RunDocument();
      final t = doc.runFor('CPU', 'CPU', 'M1').openTest(header(
            id: 'memory-latency',
            title: 'Memory latency',
            category: BenchCategory.latency,
            shape: TestShape.heterogeneous,
            direction: Direction.lowerIsBetter,
            units: nsUnits,
            description: 'What the wait for one memory read costs.',
          ));
      t.metrics.addAll(const [
        MetricResult(
            id: 'L1', value: 1.26, description: 'The small cache inside the core.'),
        MetricResult(
            id: 'DRAM x8',
            value: 16.15,
            description: 'Eight independent chases at once.'),
        MetricResult(id: 'page_stride', value: 16.28),
      ]);

      expect(t.description, 'What the wait for one memory read costs.');
      expect(
          t.metrics
              .where((m) => m.description.isNotEmpty)
              .map((m) => m.id),
          ['L1', 'DRAM x8']);
    });

    test('an undocumented test offers no info', () {
      final doc = RunDocument();
      final t = doc.runFor('Metal', 'Metal', 'M1').openTest(header());
      t.metrics.add(const MetricResult(id: 'x1', value: 100));
      expect(t.description, isEmpty);
      expect(t.metrics.single.description, isEmpty);
    });

    test('lower-is-better picks the minimum', () {
      final doc = RunDocument();
      final t = doc.runFor('Metal', 'Metal', 'M1').openTest(header(
          id: 'kernel-launch-latency',
          title: 'Kernel launch latency',
          category: BenchCategory.latency,
          shape: TestShape.homogeneous,
          direction: Direction.lowerIsBetter,
          units: const Units(
              symbol: 's', quantity: Quantity.seconds)));
      t.metrics.addAll(const [
        MetricResult(id: 'dispatch', value: 5.2),
        MetricResult(id: 'roundtrip', value: 188.0),
      ]);
      expect(t.peakMetric!.value, 5.2);
    });

    test('all-skipped tests partition into unsupported', () {
      final doc = RunDocument();
      final run = doc.runFor('Metal', 'Metal', 'M1');
      run.openTest(header()).metrics.add(const MetricResult(id: 'x1', value: 100));
      run
          .openTest(header(
              id: 'double-precision-compute', title: 'Double-precision compute'))
          .metrics
          .add(const MetricResult(
              id: 'double',
              status: ResultStatus.unsupported,
              reason: 'nope'));
      final group = run.categories.single;
      expect(group.supported, hasLength(1));
      expect(group.unsupported, hasLength(1));
      expect(run.unavailable.single.reason, 'nope');
    });

    test('unavailable collects whole tests and individual readings', () {
      final doc = RunDocument();
      final run = doc.runFor('CUDA', 'CUDA', 'RTX');
      // A test that measured most of its readings, missing one.
      run.openTest(header(
          id: 'gemm',
          title: 'Matrix multiply',
          shape: TestShape.heterogeneous))
        ..metrics.add(const MetricResult(id: 'fp32', value: 14.87))
        ..metrics.add(const MetricResult(
            id: 'mxfp4',
            status: ResultStatus.unsupported,
            reason: 'requires Blackwell'));
      // A test that measured nothing at all.
      run.openTest(header(id: 'matrix-compute', title: 'Matrix engine')).metrics.add(
          const MetricResult(
              id: 'fp64',
              status: ResultStatus.unsupported,
              reason: 'no fp64 tensor cores'));

      final items = run.unavailable;
      expect(items, hasLength(2));
      // The whole-test one is named by the test alone.
      expect(items.map((i) => i.title),
          ['Matrix multiply › mxfp4', 'Matrix engine']);
      // The measured test still shows up top with only its measurement.
      final gemm = run.categories.single.tests.first;
      expect(gemm.okMetrics.map((m) => m.id), ['fp32']);
    });

    test('builds from a saved document', () {
      final doc = RunDocument.fromJson({
        'schema': 'xpupeak/run',
        'format_version': 4,
        'generator': {'name': 'XpuPeak', 'version': '4.0.0'},
        'generated_at': '2026-08-29T14:03:11Z',
        'duration_s': 12.5,
        'cancelled': true,
        'build': {
          'backends': [
            {'name': 'CPU', 'kind': 'cpu'},
            {'name': 'ONNX', 'kind': 'ai', 'portable': true},
          ]
        },
        'system': {
          'os': {'name': 'Macintosh'},
          'soc': 'Apple M1 Pro',
        },
        'invocation': {
          'argv': ['xpupeak', '--verbose'],
          'verbose': true,
        },
        'log': [
          {
            'elapsed_s': 0.4,
            'level': 'warning',
            'backend': 'ONNX',
            'message': 'QNN EP not found'
          }
        ],
        'devices': [
          {
            'backend': 'CPU',
            'platform': 'CPU',
            'name': 'X',
            'driver': '',
            'type': 'cpu',
            'properties': [
              {'key': 'Cores', 'value': '10'},
              {'key': 'RAM', 'value': '32.0 GB'},
            ],
            'tests': [
              {
                'id': 'single-precision-compute',
                'title': 'Single-precision compute',
                'variant': 'NEON',
                'category': 'compute',
                'shape': 'homogeneous',
                'direction': 'higher_is_better',
                'quantity': 'flops',
                'unit': 'FLOPS',
                'description': 'Peak arithmetic speed.',
                'metrics': [
                  {
                    'id': 'ST',
                    'value': 251.0,
                    'description': 'One core.'
                  },
                ],
              },
              {
                'id': 'matrix-compute',
                'title': 'Matrix engine',
                'category': 'compute',
                'shape': 'heterogeneous',
                'direction': 'higher_is_better',
                'quantity': 'flops',
                'unit': 'FLOPS',
                'metrics': [
                  {'id': 'bf16', 'status': 'unsupported', 'reason': 'no AMX'},
                ],
              },
            ],
          },
        ],
      });

      final run = doc.runs.single;
      expect(doc.meta!.cancelled, isTrue);
      expect(doc.meta!.system['soc'], 'Apple M1 Pro');
      expect(doc.meta!.osName, 'Macintosh');
      expect(doc.log.single.message, 'QNN EP not found');
      expect(doc.log.single.level, LogLevel.warning);
      expect(doc.log.single.backend, 'ONNX');
      expect(doc.problems, hasLength(1));
      expect(doc.meta!.builtBackends, ['CPU', 'ONNX']);
      expect(doc.meta!.verbose, isTrue);
      expect(run.props.map((p) => p.key), ['Cores', 'RAM']);

      final group = run.categories.single;
      expect(group.supported, hasLength(1));
      expect(group.unsupported, hasLength(1));

      final sp = group.supported.single;
      // The variant is metadata now, not part of the name -- and shows beside
      // it rather than being un-slugged out of the tag.
      expect(sp.id, 'single-precision-compute');
      expect(sp.variant, 'NEON');
      expect(sp.displayTitle, contains('NEON'));
      expect(sp.description, 'Peak arithmetic speed.');
      expect(sp.metrics.single.description, 'One core.');
      expect(sp.units.quantity, Quantity.flops);
    });

    test('two devices of the same name stay two runs', () {
      // MoltenVK exposes one GPU twice, and a multi-GPU box has N identical
      // cards.  Keyed on the name alone they folded into one run, and every
      // test came out with two of every reading.
      final doc = RunDocument();
      doc.runFor('Vulkan', 'Vulkan', 'Apple M1 Pro', 0)
          .openTest(header())
          .metrics
          .add(const MetricResult(id: 'x1', value: 100));
      doc.runFor('Vulkan', 'Vulkan', 'Apple M1 Pro', 1)
          .openTest(header())
          .metrics
          .add(const MetricResult(id: 'x1', value: 90));

      expect(doc.runs, hasLength(2));
      expect(doc.runs.map((r) => r.index), [0, 1]);
      for (final r in doc.runs) {
        expect(r.categories.single.tests.single.metrics, hasLength(1));
      }
    });

    test('a driver update does not split a run', () {
      // Driver is metadata, not identity: a baseline stays comparable across
      // one, which is exactly the comparison people want.
      final doc = RunDocument();
      doc.runFor('CUDA', 'CUDA', 'RTX 5060', 0).software =
          const SoftwareInfo(driver: '580.65');
      doc.runFor('CUDA', 'CUDA', 'RTX 5060', 0).software =
          const SoftwareInfo(driver: '581.00');
      expect(doc.runs, hasLength(1));
    });

    test('a document with no devices loads empty', () {
      final doc = RunDocument.fromJson({'format_version': 4});
      expect(doc.isEmpty, isTrue);
    });
  });

  group('RunSummary', () {
    test('rename round-trips through json', () {
      final doc = RunDocument();
      doc
          .runFor('CPU', 'CPU', 'M1')
          .openTest(const TestHeader(id: 't', title: 't'))
          .metrics
          .add(const MetricResult(id: 'm', value: 1));
      final summary = RunSummary.fromDocument(
        id: '20260712_094501',
        fileName: '20260712_094501.xpupeak.json',
        doc: doc,
        startedAt: DateTime(2026, 7, 12, 9, 45, 1),
        durationMs: 100,
        cancelled: false,
      );
      // Unnamed runs are titled by their timestamp id, not by the device.
      expect(summary.displayTitle, '20260712_094501');
      final named = summary.withName('after undervolt');
      expect(named.displayTitle, 'after undervolt');
      final roundTripped = RunSummary.fromJson(named.toJson());
      expect(roundTripped.name, 'after undervolt');
      expect(roundTripped.devices, ['M1']);
      // Clearing the name falls back to the timestamp id.
      expect(named.withName('').displayTitle, '20260712_094501');
    });
  });

  test('devices of one name are told apart by their line, then their index',
      () {
    DeviceDescription onnx(int index, String name, String provider) =>
        DeviceDescription.fromJson({
          'backend': 'ONNX',
          'name': name,
          'type': 'gpu',
          'device_index': index,
          'software': {'provider': provider, 'version': '1.32.0'},
        });
    const adreno = 'Qualcomm(R) Adreno(TM) X1-45 GPU';
    expect(
        deviceTitles([
          onnx(0, 'Qualcomm Hexagon NPU', 'QNNExecutionProvider'),
          onnx(1, adreno, 'QNNExecutionProvider'),
          onnx(2, adreno, 'DmlExecutionProvider'),
          onnx(3, adreno, 'DmlExecutionProvider'),
        ]),
        [
          'Qualcomm Hexagon NPU',
          '$adreno · ONNX Runtime 1.32.0 · QNN provider',
          '$adreno · ONNX Runtime 1.32.0 · Dml provider · #2',
          '$adreno · ONNX Runtime 1.32.0 · Dml provider · #3',
        ]);
    // A name that is only the kind's word is no Name row of its own.
    final rows = deviceRows(onnx(0, 'GPU', 'CUDAExecutionProvider'),
        processor: const ProcessorInfo(
            id: 'gpu0', kind: 'gpu', name: 'NVIDIA GeForce RTX 5060'));
    expect([for (final r in rows) r.label],
        ['Implementation', 'Provider']);
  });

  group('formatValue', () {
    const flops = Units(symbol: 'FLOPS', quantity: Quantity.flops);
    const s = Units(symbol: 's', quantity: Quantity.seconds);
    const bps = Units(symbol: 'B/s', quantity: Quantity.bytesPerSecond);
    const ppm = Units(symbol: 'ppm', quantity: Quantity.ratio);

    test('slides the SI prefix instead of switching on the unit', () {
      expect(formatValue(12.5e12, flops), (value: '12.5', unit: 'TFLOPS'));
      expect(formatValue(950e9, flops), (value: '950', unit: 'GFLOPS'));
      expect(formatValue(5.2083e-6, s), (value: '5.21', unit: 'µs'));
      // Sub-microsecond latency reads in nanoseconds, not "0.12 µs".
      expect(formatValue(0.125e-6, s), (value: '125', unit: 'ns'));
      expect(formatValue(183.4e9, bps), (value: '183', unit: 'GB/s'));
    });

    test('a quantity with no ladder prints as measured', () {
      expect(formatValue(4.5, ppm), (value: '4.50', unit: 'ppm'));
    });

    test('zero and unknown units survive', () {
      expect(formatValue(0, flops), (value: '0.00', unit: 'FLOPS'));
      expect(formatValue(3, Units.empty), (value: '3.00', unit: ''));
    });
  });
}
