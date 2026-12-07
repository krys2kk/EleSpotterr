// Praca: pkt 4.6.1 „Struktura aplikacji”
import 'package:flutter/material.dart';
import 'package:frontend/screens/home_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const EleSpotterApp());
}

class EleSpotterApp extends StatelessWidget {
  const EleSpotterApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'EleSpotter',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.deepPurple,
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: const HomeScreen(),
    );
  }
}