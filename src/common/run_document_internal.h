#ifndef XPUPEAK_RUN_DOCUMENT_INTERNAL_H
#define XPUPEAK_RUN_DOCUMENT_INTERNAL_H

// What the files behind include/common/run_document.h share.
// run_document.cpp is the model, run_document_writer.cpp its JSON writer and
// run_document_reader.cpp its reader.

#include <string>

// ── A dim's number, as text and in JSON ────────────────────────────────────

bool isWholeNumber(double n);
std::string numberText(double n);

// ── The schema each document names ─────────────────────────────────────────

const char kRunSchema[]     = "xpupeak/run";
const char kRunLogSchema[]  = "xpupeak/run-log";
const char kPartialSchema[] = "xpupeak/run-partial";

#endif // XPUPEAK_RUN_DOCUMENT_INTERNAL_H
