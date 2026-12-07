// Praca: pkt 4.6.3 „Komunikacja z serwerem”
// Photo -> backend over HTTP (R. Rose, Flutter i Dart. Receptury, Helion 2024, recipe 13.6). Used by home_screen.dart.

import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:http_parser/http_parser.dart';
import 'package:frontend/models/component.dart';

/// Error with a message for the user. Shown by home_screen.dart.
class ApiException implements Exception {
  const ApiException(this.message);
  final String message;

  @override
  String toString() => message;
}

/// Backend not reachable. Thrown by checkHealth.
class ServerUnavailableException extends ApiException {
  const ServerUnavailableException(super.message);
}

/// No Gemini model reachable. Thrown by checkHealth.
class VisionModelUnavailableException extends ApiException {
  const VisionModelUnavailableException(super.message);
}

class ApiService {
  ApiService({String? baseUrl, http.Client? client})
      : _baseUrl = baseUrl ?? 'http://10.0.2.2:8000', // Android emulator default
        _client = client ?? http.Client();

  final String _baseUrl;
  final http.Client _client;

  /// /health answers at once, or after ~0.5 s when it re-checks Gemini (once a minute).
  static const healthTimeout = Duration(seconds: 8);

  /// Backend worst case: main model 60 s + fallback 30 s + band reading; plus upload.
  static const identifyTimeout = Duration(seconds: 120);

  Uri get _healthUri => Uri.parse('$_baseUrl/health');
  Uri get _identifyUri => Uri.parse('$_baseUrl/identify');

  /// Checks backend and Gemini, throws if either is down. Used in identify.
  Future<void> checkHealth() async {
    final http.Response response;
    try {
      response = await _client.get(_healthUri).timeout(healthTimeout);
    } on SocketException catch (e) {
      debugPrint('ApiService.checkHealth: $e');
      throw const ServerUnavailableException(
          'Serwer EleSpotter nie odpowiada. Sprawdź, czy backend jest uruchomiony.');
    } on TimeoutException {
      throw const ServerUnavailableException(
          'Serwer EleSpotter nie odpowiedział na sprawdzenie stanu.');
    } on http.ClientException catch (e) {
      debugPrint('ApiService.checkHealth: $e');
      throw const ServerUnavailableException(
          'Serwer EleSpotter nie odpowiada. Sprawdź, czy backend jest uruchomiony.');
    }
    if (response.statusCode != 200) {
      throw ServerUnavailableException(
          'Serwer EleSpotter działa nieprawidłowo (kod ${response.statusCode}).');
    }
    final dynamic body = jsonDecode(response.body);
    final gemini = body is Map<String, dynamic> ? body['gemini'] : null;
    if (gemini is Map<String, dynamic> && gemini['available'] == false) {
      debugPrint('ApiService.checkHealth: Gemini unavailable: ${gemini['models']}');
      throw const VisionModelUnavailableException(
          'Serwer działa, ale nie ma połączenia z usługą Gemini. Spróbuj ponownie za chwilę.');
    }
  }

  /// Image -> components (health check, then /identify). Used in home_screen.dart.
  Future<List<Component>> identify(File imageFile) async {
    await checkHealth();
    try {
      final request = http.MultipartRequest('POST', _identifyUri)
        ..files.add(await http.MultipartFile.fromPath('file', imageFile.path, contentType: MediaType('image', 'jpeg'),));

      final streamed = await _client.send(request).timeout(identifyTimeout);
      final response = await http.Response.fromStream(streamed).timeout(identifyTimeout);

      if (response.statusCode == 503) {
        debugPrint('ApiService.identify 503: ${response.body}');
        throw const VisionModelUnavailableException(
            'Żaden model Gemini nie odpowiedział (przeciążenie lub brak połączenia). Spróbuj ponownie za chwilę.');
      }
      if (response.statusCode != 200) {
        debugPrint(
          'ApiService.identifyComponents error: '
          'status=${response.statusCode}, body=${response.body}',
        );
        throw ApiException('Błąd serwera: ${response.statusCode}');
      }

      final dynamic body = jsonDecode(response.body);
      if (body is! List) {
        throw const FormatException('Nieprawidłowy format odpowiedzi API');
      }

      return body
          .whereType<Map<String, dynamic>>()
          .map(Component.fromJson)
          .toList(growable: false);
    } on TimeoutException {
      throw const ApiException(
          'Serwer nie zwrócił wyniku w ciągu 2 minut. Spróbuj ponownie.');
    } on SocketException {
      throw const ServerUnavailableException(
          'Połączenie z serwerem EleSpotter zostało przerwane.');
    } catch (e, stack) {
      debugPrint('ApiService.identifyComponents exception: $e\n$stack');
      rethrow;
    }
  }
}
