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

  int get width => (xEnd - xStart).abs();
  int get height => (yEnd - yStart).abs();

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

  Map<String, dynamic> toJson() => {
        'xStart': xStart,
        'yStart': yStart,
        'xEnd': xEnd,
        'yEnd': yEnd,
      };
}

class Component {
  final String name;
  final String? description;
  final String type;
  final String? value;
  final String? technology;
  final BoundingBox location;

  const Component({
    required this.name,
    required this.type,
    required this.location,
    this.description,
    this.value,
    this.technology,
  });

  factory Component.fromJson(Map<String, dynamic> json) => Component(
        name: (json['name'] as String?) ?? '',
        description: json['description'] as String?,
        type: (json['type'] as String?) ?? '',
        value: json['value'] as String?,
        technology: json['technology'] as String?,
        location: BoundingBox.fromJson(json['location']),
      );

  Map<String, dynamic> toJson() => {
        'name': name,
        'description': description,
        'type': type,
        'value': value,
        'technology': technology,
        'location': location.toJson(),
      };
}