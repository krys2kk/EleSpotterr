// Starting point and application configuration.
//
// Likely: main()
// Likely: runApp()
// Likely: configureApp()
// Likely: initializeServices()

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