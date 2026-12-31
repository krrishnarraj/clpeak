// Finders for what flutter_test's own cannot see.
//
// find.byTooltip and WidgetTester.pageBack know the Tooltip of
// package:flutter/material.dart.  The app's is material_ui's, a class of its
// own, and CIconButton keeps its tooltip out of the semantics tree
// (excludeFromSemantics), so a widget's type is the only way to it.
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

/// The widget under material_ui's [Tooltip] with this [message]: what
/// `find.byTooltip(message)` finds in a package:flutter/material.dart app.
Finder byTooltip(String message) => find.byWidgetPredicate(
    (w) => w is Tooltip && w.message == message,
    description: 'Tooltip "$message"');

/// What `tester.pageBack()` does: tap the one back button on screen.
Future<void> pageBack(WidgetTester tester) async {
  final back = byTooltip('Back');
  expect(back, findsOneWidget, reason: 'One back button expected on screen');
  await tester.tap(back);
}
