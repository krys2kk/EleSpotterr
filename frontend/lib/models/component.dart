import 'dart:ui';

class BoundingBox {
  final int xStart;
  final int yStart;
  final int xEnd;
  final int yEnd;

  const BoundingBox({
    required this.xStart,
    required this.yStart,
    required this.xEnd,
    required this.yEnd,
  });

  // NIEUZYWANE: ekran wynikow liczy rozmiar z toRect()
  // int get width => (xEnd - xStart).abs();
  // int get height => (yEnd - yStart).abs();

  Rect toRect() {
    final left = (xStart < xEnd ? xStart : xEnd).toDouble();
    final right = (xStart < xEnd ? xEnd : xStart).toDouble();
    final top = (yStart < yEnd ? yStart : yEnd).toDouble();
    final bottom = (yStart < yEnd ? yEnd : yStart).toDouble();
    return Rect.fromLTRB(left, top, right, bottom);
  }

  factory BoundingBox.fromJson(dynamic json) {
    if (json is List && json.length >= 4) {
      return BoundingBox(
        xStart: (json[0] as num).round(),
        yStart: (json[1] as num).round(),
        xEnd: (json[2] as num).round(),
        yEnd: (json[3] as num).round(),
      );
    }
    if (json is Map) {
      return BoundingBox(
        xStart: (json['xStart'] as num).round(),
        yStart: (json['yStart'] as num).round(),
        xEnd: (json['xEnd'] as num).round(),
        yEnd: (json['yEnd'] as num).round(),
      );
    }
    throw const FormatException('Invalid bounding box JSON');
  }

  // NIEUZYWANE: aplikacja tylko parsuje odpowiedz API, nigdy nie serializuje
  // Map<String, dynamic> toJson() => {
  //       'xStart': xStart,
  //       'yStart': yStart,
  //       'xEnd': xEnd,
  //       'yEnd': yEnd,
  //     };
}

({Offset start, Offset end})? _axisFromJson(dynamic raw) {
  if (raw is! List || raw.length != 2) return null;
  final a=raw[0], b=raw[1];
  if (a is! List || b is! List || a.length != 2 || b.length != 2 || a == (null, null) || b == (null, null)) return null;
  return (
    start: Offset((a[0] as num).toDouble(), (a[1] as num).toDouble()),
    end: Offset((b[0] as num).toDouble(), (b[1] as num).toDouble()),
  );
}

class Component {
  final String name;
  final String? description;
  final String type;
  final String? value;
  final String? technology;
  final BoundingBox location;
  final ({Offset start, Offset end})? axis;
  final List<String>? bands;
  final String? valueWarning;

  const Component({
    required this.name,
    required this.type,
    required this.location,
    this.description,
    this.value,
    this.technology,
    this.axis,
    this.bands,
    this.valueWarning,
  });

  factory Component.fromJson(Map<String, dynamic> json) => Component(
        name: (json['name'] as String?) ?? '',
        description: json['description'] as String?,
        type: (json['type'] as String?) ?? '',
        value: json['value'] as String?,
        technology: json['technology'] as String?,
        location: BoundingBox.fromJson(json['location']),
        axis: _axisFromJson(json['axis']),
        bands: (json['bands'] as List?)?.whereType<String>().toList(),
        valueWarning: json['value_warning'] as String?,
      );

  // NIEUZYWANE: aplikacja tylko parsuje odpowiedz API, nigdy nie serializuje
  // Map<String, dynamic> toJson() => {
  //       'name': name,
  //       'description': description,
  //       'type': type,
  //       'value': value,
  //       'technology': technology,
  //       'location': location.toJson(),
  //     };
}