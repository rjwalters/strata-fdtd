import { afterEach, describe, expect, it, vi } from 'vitest'
import { LEARNING_PATHS } from './learning-paths'

afterEach(() => {
  vi.unstubAllEnvs()
  vi.resetModules()
})

describe('acoustics tutorial recordings', () => {
  it('resolves every tutorial step to a configured demo', async () => {
    vi.stubEnv('VITE_R2_BUCKET_URL', 'https://fixtures.example')
    const { getDemoBasePath, getDemoConfig } = await import('./demos')
    const steps = LEARNING_PATHS.flatMap(path => path.steps)
    expect(steps.length).toBeGreaterThan(0)
    for (const step of steps) {
      const config = getDemoConfig(step.exampleId)
      expect(config?.title).toBeTruthy()
      expect(getDemoBasePath(step.exampleId)).toBe(`https://fixtures.example/${config?.path}`)
    }
    expect(getDemoBasePath('unknown')).toBeNull()
  })

  it('keeps the catalog available without a recording host', async () => {
    vi.stubEnv('VITE_R2_BUCKET_URL', '')
    const { getDemoConfig, isR2Configured } = await import('./demos')
    expect(isR2Configured()).toBe(false)
    expect(getDemoConfig('closed-pipe')?.path).toBe('demos/organ-pipes/closed-pipe')
  })
})
