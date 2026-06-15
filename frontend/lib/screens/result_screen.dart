import 'dart:io';
import 'dart:math';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:frontend/models/component.dart';
import 'package:frontend/screens/home_screen.dart';

class ResultScreen extends StatefulWidget {
  final List<Component> components;
  final File file;

  const ResultScreen({super.key, required this.components, required this.file});

  @override
  State<ResultScreen> createState() => _ResultScreenState();
}

class _ResultScreenState extends State<ResultScreen> {
  late final Future<Size> _imageSizeFuture;

  @override
  void initState() {
    super.initState();
    _imageSizeFuture = _readImageSize(widget.file);
  }

  @override
  void dispose() {
    super.dispose();
  }

  Future<Size> _readImageSize(File file) async {
    final bytes = await file.readAsBytes();
    final codec = await ui.instantiateImageCodec(bytes);
    final frame = await codec.getNextFrame();
    final img = frame.image;
    final size = Size(img.width.toDouble(), img.height.toDouble());
    img.dispose();
    return size;
  }

  Rect _containRect({required Size input, required Size output}) {
    final scale = min(output.width / input.width, output.height / input.height);
    final fitted = Size(input.width * scale, input.height * scale);
    final dx = (output.width - fitted.width) / 2;
    final dy = (output.height - fitted.height) / 2;
    return Rect.fromLTWH(dx, dy, fitted.width, fitted.height);
  }

  Color _colorFor(Component c) {
    final seed = Object.hash(c.name, c.type, c.technology ?? '');
    final hue = (seed % 360).toDouble();
    return HSVColor.fromAHSV(1, hue, 0.75, 0.95).toColor();
  }

  void _showDetails(Component c) {
    final value = (c.value ?? '').trim();
    showDialog<void>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(c.name.isNotEmpty ? c.name : c.type),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if ((c.description ?? '').trim().isNotEmpty) ...[
              Text((c.description ?? '').trim()),
              const SizedBox(height: 12),
            ],
            if (value.isNotEmpty) Text('Wartość: $value'),
            if ((c.technology ?? '').trim().isNotEmpty)
              Text('Technologia: ${(c.technology ?? '').trim()}'),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.of(ctx).pop(),
            child: const Text('Zamknij'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Wynik analizy'),
        actions: [
          IconButton(
            tooltip: 'Wróć do startu',
            icon: const Icon(Icons.home),
            onPressed: () {
              Navigator.of(context).pushAndRemoveUntil(
                MaterialPageRoute(builder: (_) => const HomeScreen()),
                (_) => false,
              );
            },
          ),
        ],
      ),
      bottomNavigationBar: SafeArea(
        top: false,
        child: BottomAppBar(
          height: 48,
          child: Center(
            child: Text(
              'Kliknij obramowanie, aby zobaczyć szczegóły komponentu',
              style: Theme.of(context).textTheme.bodySmall,
              textAlign: TextAlign.center,
            ),
          ),
        ),
      ),
      body: SafeArea(
        child: FutureBuilder<Size>(
          future: _imageSizeFuture,
          builder: (context, snapshot) {
            if (!snapshot.hasData) {
              return const Center(child: CircularProgressIndicator());
            }
            final imageSize = snapshot.data!;

            return LayoutBuilder(
              builder: (context, constraints) {
                final available =
                    Size(constraints.maxWidth, constraints.maxHeight);
                final fitted =
                    _containRect(input: imageSize, output: available);
                final scale = fitted.width / imageSize.width;

                return GestureDetector(
                  behavior: HitTestBehavior.opaque,
                  onTap: () {},
                  child: Stack(
                    children: [
                      Positioned.fromRect(
                        rect: fitted,
                        child: Image.file(
                          widget.file,
                          fit: BoxFit.fill,
                          filterQuality: FilterQuality.high,
                        ),
                      ),
                      for (final c in widget.components)
                        _ComponentBox(
                          rect: _scaleRect(
                            _denormalizeRect(
                              c.location.toRect(),
                              imageSize,
                            ),
                            fitted,
                            scale,
                          ),
                          color: _colorFor(c),
                          onTap: () => _showDetails(c),
                        ),
                    ],
                  ),
                );
              },
            );
          },
        ),
      ),
    );
  }
}

Rect _denormalizeRect(Rect normalized, Size imageSize) {
  // Backend zwraca współrzędne znormalizowane 0–1000 względem oryginalnego obrazu.
  return Rect.fromLTRB(
    normalized.left / 1000 * imageSize.width,
    normalized.top / 1000 * imageSize.height,
    normalized.right / 1000 * imageSize.width,
    normalized.bottom / 1000 * imageSize.height,
  );
}

Rect _scaleRect(Rect original, Rect fitted, double scale) {
  final left = fitted.left + original.left * scale;
  final top = fitted.top + original.top * scale;
  final right = fitted.left + original.right * scale;
  final bottom = fitted.top + original.bottom * scale;
  return Rect.fromLTRB(left, top, right, bottom);
}

class _ComponentBox extends StatelessWidget {
  final Rect rect;
  final Color color;
  final VoidCallback onTap;

  const _ComponentBox({
    required this.rect,
    required this.color,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    // Ignore invalid / empty rectangles (backend can sometimes return garbage).
    if (rect.width <= 1 || rect.height <= 1) return const SizedBox.shrink();

    return Positioned(
      left: rect.left,
      top: rect.top,
      width: rect.width,
      height: rect.height,
      child: Material(
        color: Colors.transparent,
        child: InkWell(
          onTap: onTap,
          child: Container(
            decoration: BoxDecoration(
              border: Border.all(color: color, width: 2),
              borderRadius: BorderRadius.circular(6),
            ),
          ),
        ),
      ),
    );
  }
}