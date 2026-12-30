import type { CallVoiceInfo } from './api';

/** Current execution per model. A healthy speech service can be using
 * WebGPU for one and running the other on CPU after a device failure. */
export default function VoiceDevices({ devices }: Pick<CallVoiceInfo, 'devices'>) {
  return (
    <p className="voice-devices" role="status">
      {devices ? (
        <>
          <span>Speech to text <strong data-device={devices.stt}>{devices.stt === 'webgpu' ? 'WebGPU' : devices.hears === 'tinyasr' ? 'CPU · TinyASR' : 'CPU fallback'}</strong></span>
          <span>Text to speech <strong data-device={devices.tts}>{devices.tts === 'webgpu' ? 'WebGPU' : 'CPU fallback'}</strong></span>
        </>
      ) : 'Checking speech devices…'}
    </p>
  );
}
