/**
 * Drop zone / file picker.
 *
 * Client-side checks here are a UX convenience, not a security control -- they
 * give instant feedback instead of a round trip. The server re-validates
 * everything (magic bytes, pixel budget, size) because anything enforced only
 * in the browser is trivially bypassed with curl.
 */

import { useCallback, useRef, useState } from 'react';

interface Props {
  onFileSelected: (file: File) => void;
  disabled: boolean;
}

const ACCEPTED = ['image/jpeg', 'image/png', 'image/bmp', 'image/webp'];
const ACCEPT_ATTR = '.jpg,.jpeg,.png,.bmp,.webp';
// Matches MAX_UPLOAD_BYTES on the server. Kept in sync by hand; a mismatch only
// costs a wasted round trip, since the server is authoritative.
const MAX_BYTES = 500 * 1024 * 1024;

export function ImageUploader({ onFileSelected, disabled }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const accept = useCallback(
    (file: File | undefined) => {
      if (!file) return;
      setLocalError(null);

      if (!ACCEPTED.includes(file.type)) {
        setLocalError(`${file.type || 'That file type'} is not supported. Use JPG, PNG, BMP, or WebP.`);
        return;
      }
      if (file.size > MAX_BYTES) {
        setLocalError(
          `File is ${(file.size / 1_048_576).toFixed(1)} MB; the limit is 500 MB.`,
        );
        return;
      }
      onFileSelected(file);
    },
    [onFileSelected],
  );

  const handleDrop = useCallback(
    (event: React.DragEvent) => {
      event.preventDefault();
      setIsDragging(false);
      if (disabled) return;
      accept(event.dataTransfer.files[0]);
    },
    [accept, disabled],
  );

  return (
    <div className="uploader">
      <div
        className={`dropzone${isDragging ? ' dropzone--active' : ''}${disabled ? ' dropzone--disabled' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => !disabled && inputRef.current?.click()}
        // Keyboard-operable: a click-only dropzone is unusable without a mouse.
        role="button"
        tabIndex={disabled ? -1 : 0}
        onKeyDown={(e) => {
          if (!disabled && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        aria-disabled={disabled}
        aria-label="Upload an image for object detection"
      >
        <svg viewBox="0 0 24 24" width="34" height="34" aria-hidden="true">
          <path
            d="M12 16V4m0 0L8 8m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
        <p className="dropzone__title">
          {disabled ? 'Detecting…' : 'Drop an image, or click to browse'}
        </p>
        <p className="dropzone__hint">JPG, PNG, BMP or WebP · up to 500 MB</p>

        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT_ATTR}
          hidden
          disabled={disabled}
          onChange={(e) => {
            accept(e.target.files?.[0]);
            // Reset so selecting the same file twice still fires onChange.
            e.target.value = '';
          }}
        />
      </div>

      {localError && (
        <p className="alert alert--error" role="alert">
          {localError}
        </p>
      )}
    </div>
  );
}
