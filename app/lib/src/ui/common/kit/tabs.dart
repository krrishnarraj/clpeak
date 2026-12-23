/// One choice of several: the segmented control and the tab strip.
library;

import 'package:material_ui/material_ui.dart';

import '../../../theme/xpupeak_theme.dart';
import 'tap.dart';
import 'values.dart';

/// One option of a [CSegmented].
class CSegment<T> {
  const CSegment(this.value, this.label);

  final T value;
  final String label;
}

/// A segmented control: a grey track, the selected option raised on `segOn`.
class CSegmented<T> extends StatelessWidget {
  const CSegmented({
    super.key,
    required this.segments,
    required this.selected,
    required this.onChanged,
    this.expand = false,
    this.semanticLabel,
  });

  final List<CSegment<T>> segments;
  final T selected;
  final ValueChanged<T> onChanged;

  /// Equal widths across the width given (Theme: System / Light / Dark);
  /// otherwise each option is as wide as its label.
  final bool expand;
  final String? semanticLabel;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    Widget option(CSegment<T> s) {
      final on = s.value == selected;
      return CTap(
        onTap: () => onChanged(s.value),
        selected: on,
        focusRadius: BorderRadius.circular(CP.rPill),
        builder: (context, hovered, pressed) => Container(
          height: 40,
          padding: const EdgeInsets.symmetric(horizontal: 16),
          decoration: BoxDecoration(
            color: on
                ? t.segOn
                : (hovered
                    ? t.surface.withValues(alpha: t.isDark ? 0.12 : 0.45)
                    : Colors.transparent),
            borderRadius: BorderRadius.circular(CP.rPill),
            boxShadow: on ? t.segShadow : null,
          ),
          child: Center(
            widthFactor: 1,
            child: Text(
              s.label,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: t.label
                  .copyWith(fontSize: 14, color: on ? t.ink : t.muted),
            ),
          ),
        ),
      );
    }

    return Semantics(
      container: true,
      label: semanticLabel,
      child: Container(
        padding: const EdgeInsets.all(4),
        decoration: BoxDecoration(
          color: t.surface2,
          borderRadius: BorderRadius.circular(CP.rPill),
        ),
        child: Row(
          mainAxisSize: expand ? MainAxisSize.max : MainAxisSize.min,
          children: [
            for (var i = 0; i < segments.length; i++) ...[
              if (i > 0) const SizedBox(width: 4),
              expand
                  ? Expanded(child: option(segments[i]))
                  : option(segments[i]),
            ],
          ],
        ),
      ),
    );
  }
}

/// One tab of a [CTabStrip].
class CTab {
  const CTab(this.label, {this.count, this.key});

  final String label;

  /// Shown beside the label (a backend's test count).
  final String? count;

  /// Keys the tab's widget, for a test or a screenshot to find it by.
  final Key? key;
}

/// A tab strip, the selected tab an ink pill; framed, or [scroll] on phones.
class CTabStrip extends StatelessWidget {
  const CTabStrip({
    super.key,
    required this.tabs,
    required this.selected,
    required this.onSelected,
    this.scroll = false,
  });

  final List<CTab> tabs;
  final int selected;
  final ValueChanged<int> onSelected;
  final bool scroll;

  @override
  Widget build(BuildContext context) {
    final t = CP.of(context);
    Widget tab(int i) {
      final x = tabs[i];
      final on = i == selected;
      return CTap(
        key: x.key,
        onTap: () => onSelected(i),
        selected: on,
        focusRadius: BorderRadius.circular(CP.rPill),
        builder: (context, hovered, pressed) => Container(
          height: 40,
          padding: x.count == null
              ? const EdgeInsets.symmetric(horizontal: 18)
              : EdgeInsets.fromLTRB(16, 0, scroll ? 14 : 10, 0),
          decoration: BoxDecoration(
            color: on
                ? t.ink
                : scroll
                    ? (hovered ? cWash(t, t.surface2) : t.surface2)
                    : (hovered
                        ? t.surface2.withValues(alpha: 0.6)
                        : Colors.transparent),
            borderRadius: BorderRadius.circular(CP.rPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(x.label,
                  style: t.label.copyWith(
                      fontSize: scroll ? 14 : 14.5,
                      color: on ? t.inkOn : t.ink)),
              if (x.count != null) ...[
                SizedBox(width: scroll ? 7 : 8),
                scroll
                    ? Text(x.count!,
                        style: t.small.copyWith(
                            fontWeight: FontWeight.w600,
                            color: on ? t.inkOn : t.muted))
                    : CCount(x.count!,
                        fill: on ? t.countOn : t.surface2,
                        color: on ? t.inkOn : t.muted),
              ],
            ],
          ),
        ),
      );
    }

    if (scroll) {
      return SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 2),
        child: Row(
          children: [
            for (var i = 0; i < tabs.length; i++) ...[
              if (i > 0) const SizedBox(width: 6),
              tab(i),
            ],
          ],
        ),
      );
    }
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(5),
      decoration: BoxDecoration(
        color: t.surface,
        border: Border.all(color: t.line),
        borderRadius: BorderRadius.circular(CP.rCardLarge),
      ),
      child: Wrap(
        spacing: 4,
        runSpacing: 4,
        children: [for (var i = 0; i < tabs.length; i++) tab(i)],
      ),
    );
  }
}
