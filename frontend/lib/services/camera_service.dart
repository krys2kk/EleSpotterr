import 'package:flutter/foundation.dart';
import 'package:image_picker/image_picker.dart';

class CameraService {
  CameraService({ImagePicker? picker}) : _picker = picker ?? ImagePicker();

  final ImagePicker _picker;

  /// Opens the device camera and returns the captured image, or null
  /// if the user cancels or an error occurs.
  Future<XFile?> takePhoto() async {
    try {
      final image = await _picker.pickImage(source: ImageSource.camera);
      return image;
    } catch (e, stack) {
      debugPrint('CameraService.takePhoto error: $e\n$stack');
      return null;
    }
  }

  /// Lets the user pick an image from the gallery.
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
