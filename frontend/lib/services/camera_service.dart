import 'package:flutter/foundation.dart';
import 'package:image_picker/image_picker.dart';

class CameraService {
  CameraService({ImagePicker? picker}) : _picker = picker ?? ImagePicker();

  final ImagePicker _picker;

  /// Camera photo, or null if cancelled / error.
  Future<XFile?> takePhoto() async {
    try {
      final image = await _picker.pickImage(source: ImageSource.camera);
      return image;
    } catch (e, stack) {
      debugPrint('CameraService.takePhoto error: $e\n$stack');
      return null;
    }
  }

  /// Image from the gallery.
  Future<XFile?> selectImageFromGallery() async {
    try {
      final image = await _picker.pickImage(source: ImageSource.gallery);
      return image;
    } catch (e, stack) {
      debugPrint('CameraService.selectImageFromGallery error: $e\n$stack');
      return null;
    }
  }
}
