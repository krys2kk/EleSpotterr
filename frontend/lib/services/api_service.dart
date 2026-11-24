// Logic for sending photos to EleSpotter backend.
// Remote JSON data over HTTP: R. Rose, Flutter i Dart. Receptury, Helion 2024, recipe 13.6.

import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';
import 'package:frontend/models/component.dart';

class ApiService {
  ApiService({String? baseUrl})
      : _baseUrl = baseUrl ?? 'http://10.0.2.2:8000'; // Android emulator default

  final String _baseUrl;

  Uri get _identifyUri => Uri.parse('$_baseUrl/identify');

  /// Send image to backend /identify endpoint and parse detected components.
  Future<List<Component>> identify(File imageFile) async {
    try {
      final request = http.MultipartRequest('POST', _identifyUri)
        ..files.add(await http.MultipartFile.fromPath('file', imageFile.path, contentType: MediaType('image', 'jpeg'),));

      final streamed = await request.send();
      final response = await http.Response.fromStream(streamed);

      if (response.statusCode != 200) {
        debugPrint(
          'ApiService.identifyComponents error: '
          'status=${response.statusCode}, body=${response.body}',
        );
        throw Exception('Błąd serwera: ${response.statusCode}');
      }

      final dynamic body = jsonDecode(response.body);
      if (body is! List) {
        throw const FormatException('Nieprawidłowy format odpowiedzi API');
      }

      return body
          .whereType<Map<String, dynamic>>()
          .map(Component.fromJson)
          .toList(growable: false);
    } catch (e, stack) {
      debugPrint('ApiService.identifyComponents exception: $e\n$stack');
      rethrow;
    }
  }
}
