import 'dart:ui';

// Top-left corner and size in pixels, the CvRect layout (x, y, width, height):
// Ewaryst Rafajłowicz, Wojciech Rafajłowicz and Andrzej Rusiecki. Algorytmy przetwarzania obrazów
// i wstęp do pracy z biblioteką OpenCV. Wrocław: Oficyna Wydawnicza Politechniki Wrocławskiej, 2009,
// p. 46.
class BoundingBox {
  final int x;
  final int y;
  final int width;
  final int height;

  const BoundingBox({
    required this.x,
    required this.y,
    required this.width,
    required this.height,
  });

  Rect toRect() => Rect.fromLTWH(
      x.toDouble(), y.toDouble(), width.toDouble(), height.toDouble());

  factory BoundingBox.fromJson(dynamic json) {
    if (json is List && json.length >= 4) {
      return BoundingBox(
        x: (json[0] as num).round(),
        y: (json[1] as num).round(),
        width: (json[2] as num).round(),
        height: (json[3] as num).round(),
      );
    }
    throw const FormatException('Invalid bounding box JSON');
  }
}

({Offset start, Offset end})? _axisFromJson(dynamic raw) {
  if (raw is! List || raw.length != 2) return null;
  final a=raw[0], b=raw[1];
  if (a is! List || b is! List || a.length != 2 || b.length != 2) return null;
  return (
    start: Offset((a[0] as num).toDouble(), (a[1] as num).toDouble()),
    end: Offset((b[0] as num).toDouble(), (b[1] as num).toDouble()),
  );
}

class Component {
  final String type;
  final String? value;
  final String? technology;
  final BoundingBox location;
  final ({Offset start, Offset end})? axis;
  final List<String>? bands;
  final String? valueWarning;

  const Component({
    required this.type,
    required this.location,
    this.value,
    this.technology,
    this.axis,
    this.bands,
    this.valueWarning,
  });

  // Dart class built from the API's JSON: R. Rose, Flutter i Dart. Receptury, Helion 2024, recipe 13.3.
  factory Component.fromJson(Map<String, dynamic> json) => Component(
        type: (json['type'] as String?) ?? '',
        value: json['value'] as String?,
        technology: json['technology'] as String?,
        location: BoundingBox.fromJson(json['location']),
        axis: _axisFromJson(json['axis']),
        bands: (json['bands'] as List?)?.whereType<String>().toList(),
        valueWarning: json['value_warning'] as String?,
      );
}