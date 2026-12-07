// Praca: pkt 4.6.1 „Struktura aplikacji”; pkt 4.6.2 „Pozyskanie zdjęcia”; pkt 4.6.3 „Komunikacja z serwerem”
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:frontend/screens/result_screen.dart';
import 'package:frontend/services/api_service.dart';
import 'package:frontend/services/camera_service.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

// stateful widget (9.2), routes (12.1), error SnackBar (11.6): R. Rose, Flutter i Dart. Receptury, Helion 2024
class _HomeScreenState extends State<HomeScreen> with SingleTickerProviderStateMixin {
  late AnimationController _controller;
  late Animation<Offset> _topRightSlideAnimation;
  late Animation<Offset> _bottomLeftSlideAnimation;

  /// Error text shown to the user. Used in the photo handlers.
  String _errorMessage(Object e) {
    if (e is ApiException) return e.message;
    if (e is SocketException) return 'Brak połączenia z siecią. Sprawdź sieć i spróbuj ponownie.';
    return 'Nie udało się przetworzyć zdjęcia: $e';
  }

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(duration: const Duration(seconds: 1), vsync: this);

    _topRightSlideAnimation = Tween<Offset>(begin: const Offset(-0.5, 0.5), end: Offset.zero).animate(CurvedAnimation(parent: _controller, curve: Curves.easeOutBack));

    _bottomLeftSlideAnimation = Tween<Offset>(begin: const Offset(0.5, -0.5), end: Offset.zero).animate(CurvedAnimation(parent: _controller, curve: Curves.easeOutBack));

    _controller.forward();
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final primaryColor = Theme.of(context).primaryColor;
    final secondaryColor = Theme.of(context).colorScheme.secondary;

    return Scaffold(
      body: Stack(
        children: [
          SlideTransition(
            position: _bottomLeftSlideAnimation,
            child: ClipPath(
              clipper: BottomLeftClipper(),
              child: _buildDiagonalButton(
                context: context,
                color: primaryColor,
                icon: Icons.camera_alt,
                label: "Zrób zdjęcie",
                alignment: Alignment.bottomLeft,
                onTap: () async {
                  final cameraService = CameraService();
                  final apiService = ApiService();

                  try {
                    final photo = await cameraService.takePhoto();
                    if (photo == null) return;

                    showDialog<void>(
                      context: context,
                      barrierDismissible: false,
                      builder: (_) => const Center(
                        child: CircularProgressIndicator(),
                      ),
                    );

                    final file = File(photo.path);
                    final components = await apiService.identify(file);
                    if (!mounted) return;

                    Navigator.of(context, rootNavigator: true).pop();

                    await Navigator.of(context).push(
                      MaterialPageRoute(
                        builder: (_) => ResultScreen(
                          components: components,
                          file: file,
                        ),
                      ),
                    );
                  } catch (e) {
                    if (!mounted) return;
                    Navigator.of(context, rootNavigator: true).pop();
                    final message = _errorMessage(e);
                    ScaffoldMessenger.of(context).showSnackBar(
                      SnackBar(content: Text(message)),
                    );
                  }
                },
              ),
            ),
          ),  
          SlideTransition(
            position: _topRightSlideAnimation,
            child: ClipPath(
              clipper: TopRightClipper(),
              child: _buildDiagonalButton(
                context: context,
                color: secondaryColor,
                icon: Icons.photo_library,
                label: "Wybierz zdjęcie z galerii",
                alignment: Alignment.topRight,
                onTap: () async {
                  final cameraService = CameraService();
                  final apiService = ApiService();

                  try {
                    final photo = await cameraService.selectImageFromGallery();
                    if (photo == null) return;

                    showDialog<void>(
                      context: context,
                      barrierDismissible: false,
                      builder: (_) => const Center(
                        child: CircularProgressIndicator(),
                      ),
                    );

                    final file = File(photo.path);
                    final components = await apiService.identify(file);
                    if (!mounted) return;

                    Navigator.of(context, rootNavigator: true).pop();

                    await Navigator.of(context).push(
                      MaterialPageRoute(
                        builder: (_) => ResultScreen(
                          components: components,
                          file: file,
                        ),
                      ),
                    );
                  } catch (e) {
                    if (!mounted) return;
                    Navigator.of(context, rootNavigator: true).pop();
                    final message = _errorMessage(e);
                    ScaffoldMessenger.of(context).showSnackBar(
                      SnackBar(content: Text(message)),
                    );
                  }
                },
              ),
            ),
          ),
          IgnorePointer(
            child: CustomPaint(
              size: Size.infinite,
              painter: DiagonalLinePainter(),
            ),
          ),
        ],
      ),
    );
  }
  Widget _buildDiagonalButton({
    required BuildContext context,
    required Color color,
    required IconData icon,
    required String label,
    required Alignment alignment,
    required VoidCallback onTap,
  }) {
    return Material(
      color: color,
      child: InkWell(
        onTap: onTap,
        child: Container(
          width: double.infinity,
          height: double.infinity,
          padding: const EdgeInsets.all(30),
          alignment: alignment,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(icon, size: 50, color: Colors.white),
              const SizedBox(height: 10),
              Text(
                label,
                style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                  color: Colors.white,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class BottomLeftClipper extends CustomClipper<Path> {
  @override
  Path getClip(Size size) {
    final path = Path();
    path.lineTo(0, size.height);
    path.lineTo(size.width, size.height);
    path.lineTo(size.width, size.height*0.3);
    path.lineTo(0, size.height*0.7);
    path.close();
    return path;
  }

  @override
  bool shouldReclip(CustomClipper<Path> oldClipper) => false;
}

class TopRightClipper extends CustomClipper<Path> {
  @override
  Path getClip(Size size) {
    final path = Path();
    path.lineTo(size.width, 0);
    path.lineTo(size.width, size.height*0.3);
    path.lineTo(0, size.height*0.7);
    path.lineTo(0, 0);
    path.close();
    return path;
  }

  @override
  bool shouldReclip(CustomClipper<Path> oldCClipper) => false;
}

class DiagonalLinePainter extends CustomPainter {
  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    paint.color = Colors.white;
    paint.strokeWidth = 15.0;
    paint.style = PaintingStyle.stroke;
    
    canvas.drawLine(
      Offset(0, size.height*0.7),
      Offset(size.width, size.height*0.3),
      paint,
    );
  }

  @override
  bool shouldRepaint(CustomPainter oldDelegate) => false;
}